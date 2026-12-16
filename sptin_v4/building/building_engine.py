"""Building decision per candidate object: independent voters added by the log-odds fuser."""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.fuser import flag_uncertain, fuse, logit, ramp, weights_for
from sptin_v4.voters.map_voter import map_score

logger = logging.getLogger("sptin_v4")


def _has(df: pd.DataFrame, col: str) -> bool:
    return col in df and bool(np.isfinite(df[col].to_numpy(dtype=np.float64)).any())


def see_through_fraction(ctx: PipelineContext) -> float:
    """Share of raised points (HAG >= 1.5 m) lying more than 2 m below the top surface of their cell.

    Measures from the data whether the sensor sees INTO vegetation, independent of the file's type
    label: Ouistreham LiDAR 0.11, Multan drone photogrammetry 0.012 (drone data only has the outer skin,
    so trees look solid and smooth there).
    """
    if "see_through_frac" in ctx.reports:
        return float(ctx.reports["see_through_frac"])
    up = (~ctx.is_ground) & (ctx.hag >= 1.5)
    if not np.any(up):
        f = 0.0
    else:
        top = ctx.rasters["dsm"].ravel()[ctx.cell[up]]
        f = float(np.mean(ctx.xyz[up, 2] < top - C.SEE_THROUGH_DEPTH_M))
    ctx.reports["see_through_frac"] = round(f, 4)
    return f



def _rect_eff(cands: pd.DataFrame) -> np.ndarray:
    """Outline regularity: right-angled walls, or a clean circle (domes, tanks, round huts score like a
    rectangle). Circle when sigma_R / R < OUTLINE["circle_max_res"] and radius >= circle_min_r_m."""
    r = cands["rectilin"].to_numpy(dtype=np.float64)
    if "circ_res" not in cands:
        return r
    O = C.OUTLINE
    cr = cands["circ_res"].to_numpy(dtype=np.float64)
    rad = np.sqrt(cands["area_m2"].to_numpy(dtype=np.float64) / np.pi)
    circle = np.isfinite(cr) & (cr < O["circle_max_res"]) & (rad >= O["circle_min_r_m"])
    return np.where(circle, np.fmax(r, O["circle_rectilin"]), r)


def context_votes(ctx: PipelineContext, cands: pd.DataFrame, scores: dict, total: np.ndarray) -> np.ndarray:
    """Second pass, positive only: small or low candidates that line up with the confident buildings
    around them, or lean flush against one, get a bonus (sheds, garages, single-storey annexes).

    Only for non-strip, non-green, smooth candidates; never negative (an isolated barn at an odd angle
    keeps its score)."""
    O = C.OUTLINE
    n = len(cands)
    out = np.zeros(n, np.float32)
    a = lambda col: cands[col].to_numpy(dtype=np.float64)  # noqa: E731
    area, hgt = a("area_m2"), a("height_med")
    conf = (total > O["confident_total"]) & (area >= O["confident_min_area"])
    if conf.sum() < 1 or "outline_angle" not in cands:
        ctx.reports["building_context"] = {"confident": int(conf.sum()), "aligned": 0, "shared_wall": 0}
        return out
    small = (area >= O["small_min_area"]) & (area <= O["small_max_area"])
    low = (hgt >= O["low_min_h"]) & (hgt <= O["low_max_h"])
    z = lambda k: np.nan_to_num(np.asarray(scores[k], np.float64)) if scores.get(k) is not None else np.zeros(n)  # noqa: E731
    ok = (small | low) & ~conf & (z("ribbon") == 0) & (z("green") >= O["max_green_penalty"]) \
        & ((z("pt_flat") if scores.get("pt_flat") is not None else z("roughness")) >= 0)
    # 1) alignment with the confident buildings within radius (2 dominant directions, mod 90)
    cx, cy, ang = a("cx"), a("cy"), a("outline_angle")
    ci = np.flatnonzero(conf)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[cx[ci], cy[ci]])
    aligned = np.zeros(n, bool)
    for i in np.flatnonzero(ok & np.isfinite(ang)):
        nb = tree.query_ball_point([cx[i], cy[i]], O["context_radius_m"])
        if len(nb) < O["context_min_neighbours"]:
            continue
        na = ang[ci[nb]]
        w = area[ci[nb]]
        good = np.isfinite(na)
        if not good.any():
            continue
        # dominant direction (length/area weighted circular mean on the 4-fold circle)
        dom = (np.degrees(np.angle((w[good] * np.exp(4j * np.radians(na[good]))).sum())) / 4.0) % 90.0
        d = abs((ang[i] - dom + 45.0) % 90.0 - 45.0)
        aligned[i] = d <= O["align_tol_deg"]
    # 2) shared wall: share of the candidate's outline touching a confident building's cells
    lab = ctx.rasters["cand_label"]
    ids = cands.index.to_numpy()
    conf_mask = np.isin(lab, ids[ci])
    from scipy import ndimage
    near_conf = ndimage.binary_dilation(conf_mask, np.ones((3, 3), bool), iterations=max(1, int(round(O["wall_touch_m"] / ctx.grid.res))))
    shared = np.zeros(n, bool)
    sl = ndimage.find_objects(lab)
    for i in np.flatnonzero(ok):
        cid = int(ids[i])
        if cid - 1 >= len(sl) or sl[cid - 1] is None:
            continue
        s_ = tuple(slice(max(x.start - 2, 0), x.stop + 2) for x in sl[cid - 1])
        m = lab[s_] == cid
        rim = m & ~ndimage.binary_erosion(m)
        if rim.sum() == 0:
            continue
        shared[i] = (rim & near_conf[s_]).sum() / rim.sum() >= O["wall_min_share"]
    out += np.where(aligned, O["align_bonus"], 0.0).astype(np.float32)
    out += np.where(shared, O["wall_bonus"], 0.0).astype(np.float32)
    out = np.minimum(out, O["context_max"]).astype(np.float32)
    ctx.reports["building_context"] = {"confident": int(conf.sum()), "eligible": int(ok.sum()),
                                       "aligned": int(aligned.sum()), "shared_wall": int(shared.sum())}
    return out

def building_scores(ctx: PipelineContext, cands: pd.DataFrame) -> dict[str, np.ndarray | None]:
    """Per-candidate log-odds score of every building voter (None = abstains)."""
    mod = ctx.modality
    # per-file self-calibration: thresholds of the noise-dependent geometry voters are placed between
    # this file's own clear roofs and clear vegetation, and each voter's strength follows how well
    # it separates them here (sptin_v4/building/calibrate.py)
    over, strength = {}, {}
    if C.CALIB.get("enabled", True):
        from sptin_v4.building.calibrate import calibrate_ramps

        over, strength, rep = calibrate_ramps(cands, mod)
        ctx.reports["building_calibration"] = rep
    R = {k: ({mod: over[k]} if k in over else v) for k, v in C.BUILDING_RAMPS.items()}
    a = lambda col: cands[col].to_numpy(dtype=np.float64)  # noqa: E731
    if _has(cands, "ndvi_mean"):
        green = ramp(a("ndvi_mean"), R["ndvi"][mod])
    elif _has(cands, "exg_rel_mean"):
        green = ramp(a("exg_rel_mean"), R["exg_rel"][mod])
    else:
        green = None
    has_pt = _has(cands, "pt_planar_frac")
    pt_ok = np.isfinite(a("pt_planar_frac")) if has_pt else np.zeros(len(cands), bool)
    planarity = ramp(a("plane_res_med"), R["planarity"][mod]) if _has(cands, "plane_res_med") else None
    if planarity is not None:
        # the 3D facet test supersedes the DSM one where the object has enough points
        # (the DSM version is fooled by scan gaps, e.g. the white-roof building on Ouistreham)
        planarity = np.where(pt_ok, np.nan, planarity).astype(np.float32)
    thin = a("thinness") if _has(cands, "thinness") else np.zeros(len(cands))
    ribbon = np.where(((a("min_width_m") < C.RIBBON_MAX_WIDTH_M) & (a("elongation") > C.RIBBON_MIN_ELONGATION))
                      | ((a("min_width_m") < C.RIBBON_THIN_MAX_WIDTH_M) & (thin > C.RIBBON_MIN_THINNESS))
                      | ((a("area_m2") >= C.RIBBON_EDGE_MIN_AREA_M2)
                         & ((a("edge_frac") if _has(cands, "edge_frac") else np.zeros(len(cands))) >= C.RIBBON_EDGE_FRAC)
                         # a narrow LONG building (3 m x 25 m) is also ~100 % "edge": only green or rough
                         # strips (hedges) or very thin ones (wall tops) count as strips here
                         & ((np.nan_to_num(a("exg_rel_mean") if _has(cands, "exg_rel_mean") else np.zeros(len(cands)))
                             >= C.RIBBON_EDGE_MIN_EXG)
                            | (np.nan_to_num(a("rough_med")) >= C.RIBBON_EDGE_MIN_ROUGH)
                            | (a("min_width_m") < C.RIBBON_EDGE_THIN_WIDTH_M))),
                      C.RIBBON_SCORE, 0.0).astype(np.float32)
    # vehicles / trailers / containers: flat, boxy, raised -> look like small buildings to geometry.
    # Box-size test is weak on its own (narrow garden sheds match it); DALES' car+truck classes decide.
    V = C.VEHICLE
    box = (a("min_width_m") <= V["max_width_m"]) & (a("length_m") >= V["min_length_m"]) \
        & (a("length_m") <= V["max_length_m"]) & (a("height_med") >= V["min_height_m"]) \
        & (a("height_med") <= V["max_height_m"])
    long_box = box & (a("length_m") >= V["long_min_length_m"])
    vehicle_box = np.where(long_box, V["long_box_score"], np.where(box, V["box_score"], 0.0)).astype(np.float32)
    vehicle_dales = ramp(a("dales_vehicle"), V["dales_ramp"]) if _has(cands, "dales_vehicle") else None
    votes = {
        "roughness": ramp(a("rough_med"), R["roughness"][mod]),
        "step_edge": ramp(a("step_frac"), R["step_edge"][mod]),
        "planarity": planarity,
        # an outline of a few cells always looks boxy: scale the vote by how many cells the perimeter has
        "rectilin": (ramp(_rect_eff(cands), R["rectilin"][mod]) * np.clip(
            (np.sqrt(a("area_m2")) / ctx.grid.res - C.RECTILIN_MIN_SIDE_CELLS) / C.RECTILIN_FULL_SIDE_CELLS, 0, 1)
        ).astype(np.float32) if _has(cands, "rectilin") else None,
        "pt_flat": ramp(a("pt_planar_frac"), R["pt_flat"][mod]) if has_pt else None,
        "pt_disp": ramp(a("pt_normal_disp"), R["pt_disp"][mod]) if _has(cands, "pt_normal_disp") else None,
        "penetration": ramp(a("pen"), R["penetration"][mod]) if mod == "airborne_lidar" else None,
        "green": green,
        "texture": ramp(a("texture_rel_mean"), R["texture"][mod]) if _has(cands, "texture_rel_mean") else None,
        "min_width": ramp(a("min_width_m"), R["min_width"][mod]),
        "ribbon": ribbon,
        "vehicle_box": vehicle_box,
        "vehicle_dales": vehicle_dales,
        "map": map_score(a("map_frac")) if "map_inside" in ctx.rasters else None,
        "dales": logit(a("dales_bldg")) if _has(cands, "dales_bldg") else None,
        "flair": logit(a("flair_bldg")) if _has(cands, "flair_bldg") else None,
        "sam3": logit(a("sam3_bldg")) if _has(cands, "sam3_bldg") else None,
    }
    for name, f in strength.items():
        if votes.get(name) is not None:
            votes[name] = (votes[name] * f).astype(np.float32)
    # Correlated voters: roughness, DSM planarity, facet flatness and normal dispersion all measure "is the
    # top smooth and flat". A trailer or container collects that one fact four times (+6.5) and drowns
    # DALES' "vehicle" or the box-shape vote. Smoothness proves "not vegetation", not "building": cap the
    # group's POSITIVE total; negative evidence (rough foliage) stays uncapped.
    grp = [g for g in C.SMOOTH_GROUP if votes.get(g) is not None]
    if grp and C.SMOOTH_GROUP_MAX is not None:
        tot = np.zeros(len(cands), np.float64)
        for g in grp:
            tot += np.nan_to_num(np.asarray(votes[g], np.float64)) * C.BUILDING_WEIGHTS.get(g, {}).get(mod, 1.0)
        scale = np.where(tot > C.SMOOTH_GROUP_MAX, C.SMOOTH_GROUP_MAX / np.maximum(tot, 1e-9), 1.0)
        for g in grp:
            votes[g] = (np.asarray(votes[g], np.float64) * scale).astype(np.float32)
    # Data that cannot see into vegetation (drone photogrammetry, whatever its label): trees come out
    # as solid, smooth skins, so "laser did not get through" and "flat facets" do not mean roof there.
    st = see_through_fraction(ctx)
    nr = getattr(ctx, "number_of_returns", None)
    multi = nr is not None and float(np.mean(np.asarray(nr) > 1)) > C.MULTI_RETURN_MIN_SHARE
    ctx.reports["multi_return_share_gt1"] = None if nr is None else round(float(np.mean(np.asarray(nr) > 1)), 4)
    if st < C.SEE_THROUGH_MIN and not multi:   # multi-return data is LiDAR even in a treeless city
        votes["penetration"] = None
        if votes.get("pt_flat") is not None:
            votes["pt_flat"] = (votes["pt_flat"] * C.SOLID_SURFACE_PT_FLAT_FACTOR).astype(np.float32)
        logger.info("Solid-surface data (see-through %.3f < %.2f): penetration off, facet flatness x%.1f",
                    st, C.SEE_THROUGH_MIN, C.SOLID_SURFACE_PT_FLAT_FACTOR)
    return votes


def decide_buildings(ctx: PipelineContext, cands: pd.DataFrame) -> pd.DataFrame:
    """Fuse building votes per candidate, write CSV reports and ``ctx.rasters["bldg_accepted"]``."""
    lab = ctx.rasters.get("cand_label")
    if cands is None or len(cands) == 0 or lab is None:
        ctx.rasters["bldg_accepted"] = np.zeros(ctx.grid.shape, np.int32)
        ctx.reports.update(n_candidates=0, n_buildings=0)
        return cands if cands is not None else pd.DataFrame()
    scores = building_scores(ctx, cands)
    total, contrib = fuse(scores, weights_for(C.BUILDING_WEIGHTS, ctx.modality), C.BUILDING_PRIOR)
    if C.OUTLINE.get("context", True):
        # second pass: small / low candidates judged against the confident buildings of the first pass
        scores["context"] = context_votes(ctx, cands, scores, total)
        before = total > 0
        total, contrib = fuse(scores, weights_for(C.BUILDING_WEIGHTS, ctx.modality), C.BUILDING_PRIOR)
        ctx.reports["building_context"]["flipped_to_building"] = int(((total > 0) & ~before).sum())
    out = cands.copy()
    for name, c in contrib.items():
        out[f"w_{name}"] = np.round(c, 3)
    out["total"] = np.round(total, 3)
    out["is_building"] = total > 0
    out["uncertain"] = flag_uncertain(total, contrib)
    evidence = np.zeros(len(out), np.float32)
    for c in contrib.values():
        evidence += np.abs(c)
    out["evidence"] = np.round(evidence, 3)                      # how much the voters said, either way
    status = np.where(total >= C.DECIDE_CONFIRM, "confirmed",
                      np.where(total <= C.DECIDE_REFUTE, "refuted", "uncertain")).astype(object)
    unc = status == "uncertain"
    status[unc & (evidence < C.DECIDE_LOW_EVIDENCE)] = "uncertain_unknown"
    status[unc & (evidence >= C.DECIDE_LOW_EVIDENCE)] = "uncertain_contested"
    out["status"] = status
    out["voters"] = ",".join(sorted(contrib))

    acc_ids = out.index.to_numpy()[out["is_building"].to_numpy()]
    lut = np.zeros(int(lab.max()) + 1, dtype=np.int32)
    lut[acc_ids] = acc_ids
    ctx.rasters["bldg_accepted"] = lut[lab]

    out.to_csv(os.path.join(ctx.out_dir, "building_candidates.csv"))
    unc = out[out["uncertain"]].copy()
    unc = unc.reindex(unc["total"].abs().sort_values().index)
    unc.to_csv(os.path.join(ctx.out_dir, "building_uncertain.csv"))
    ctx.reports.update(
        n_candidates=int(len(out)),
        n_buildings=int(out["is_building"].sum()),
        n_building_uncertain=int(out["uncertain"].sum()),
        building_voters=sorted(contrib),
        building_status=out["status"].value_counts().to_dict(),
    )
    logger.info("Buildings: %d of %d candidates accepted (%d uncertain); voters=%s",
                ctx.reports["n_buildings"], len(out), ctx.reports["n_building_uncertain"], sorted(contrib))
    return out
