"""Vegetation vs unclassified for every remaining above-ground point, then the 3/4/5 height split."""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.building.candidates import pca_axes_by_label
from sptin_v4.context import PipelineContext
from sptin_v4.fuser import fuse, logit, ramp, weights_for

logger = logging.getLogger("sptin_v4")


def detect_cars(ctx: PipelineContext) -> None:
    """Mark car/truck-shaped smooth objects in ``ctx.rasters["car_like"]`` (uint8 0/1)."""
    R = ctx.rasters
    mod = ctx.modality
    ndsm = R["ndsm"]
    smooth = np.nan_to_num(R["rough"], nan=np.inf) <= C.CAND_SMOOTH_MAX_ROUGH[mod]
    not_bldg = R.get("bldg_final", np.zeros(ctx.grid.shape, np.uint8)) == 0
    mask = (ndsm >= C.CAR_MIN_HAG) & (ndsm <= C.CAR_MAX_HAG) & smooth & not_bldg
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    car = np.zeros(ctx.grid.shape, np.uint8)
    if n > 0:
        idx = np.arange(1, n + 1)
        l1, l2 = pca_axes_by_label(labels, idx, ctx.grid)
        length, width = np.sqrt(12.0 * l1), np.sqrt(12.0 * l2)
        ok = ((length >= C.CAR_MIN_LEN_M) & (length <= C.CAR_MAX_LEN_M)
              & (width >= C.CAR_MIN_WIDTH_M) & (width <= C.CAR_MAX_WIDTH_M))
        # a car-shaped object that is mostly leaf-green is a hedge or bush (drone data reconstructs
        # dense foliage as a smooth skin), never a car; tarps are handled by the paint vote
        raised = (~ctx.is_ground) & (ctx.hag >= C.CAR_MIN_HAG)
        if raised.any():
            HW = ctx.grid.nx * ctx.grid.ny
            n_pts = np.bincount(ctx.cell[raised], minlength=HW).astype(np.float64)
            n_grn = np.bincount(ctx.cell[raised], weights=is_green(ctx)[raised].astype(np.float64), minlength=HW)
            g_obj = ndimage.sum(n_grn.reshape(ctx.grid.shape), labels, idx)
            p_obj = ndimage.sum(n_pts.reshape(ctx.grid.shape), labels, idx)
            green_share = g_obj / np.maximum(p_obj, 1.0)
            ctx.reports["car_like_green_vetoed"] = int((ok & (green_share >= C.CAR_MAX_GREEN_SHARE)).sum())
            ok &= green_share < C.CAR_MAX_GREEN_SHARE
        lut = np.zeros(n + 1, np.uint8)
        lut[1:][ok] = 1
        car = lut[labels]
        ctx.reports["n_car_like"] = int(ok.sum())
    else:
        ctx.reports["n_car_like"] = 0
    R["car_like"] = car


def is_green(ctx: PipelineContext, by_colour_only: bool = False) -> np.ndarray:
    """Clearly green points (exg_rel > POLE_GREEN_EXG or ndvi > POLE_GREEN_NDVI): never steel, wire or paint."""
    f = ctx.feats
    green = np.zeros(ctx.n, bool)
    if "ndvi" in f:
        green |= np.nan_to_num(f["ndvi"], nan=-1.0) > C.POLE_GREEN_NDVI
    if "exg_rel" in f:
        green |= np.nan_to_num(f["exg_rel"], nan=-1e9) > C.POLE_GREEN_EXG
    if "_not_leaf" in f and not by_colour_only:   # yellow or faint green on a building-like surface (shape_first.py)
        green &= ~f["_not_leaf"]
    return green


def green_relative(ctx: PipelineContext) -> np.ndarray:
    """ExG relative to the file's surely-not-plant surfaces: the less green part of the ground plus
    accepted roofs (Phase 5), in robust MAD units. Falls back to the Phase 2 ``exg_rel``."""
    f = ctx.feats
    exg = f.get("exg")
    if exg is None or not np.isfinite(exg).any():
        return f["exg_rel"]
    g = exg[ctx.is_ground]
    g = g[np.isfinite(g)]
    ref = [g[g <= np.percentile(g, C.EXG_REF_GROUND_PCTL)]] if len(g) else []
    roofs = exg[ctx.labels == C.CLS_BUILDING]
    roofs = roofs[np.isfinite(roofs)]
    if len(roofs):
        ref.append(roofs)
    if not ref:
        return f["exg_rel"]
    ref = np.concatenate(ref)
    med = float(np.median(ref))
    mad = max(float(np.median(np.abs(ref - med))) * 1.4826, C.EXG_MAD_FLOOR)
    ctx.reports["veg_green_ref"] = {"median": round(med, 4), "mad": round(mad, 4), "n_roof": int(len(roofs))}
    return ((exg - med) / mad).astype(np.float32)


def spt_tree_trust(ctx: PipelineContext):
    """Can SPT be trusted on trees in THIS file? Share of clearly green raised points that SPT itself calls
    vegetation (Multan drone: 11%, Swiss drone: 90%). None when there is no SPT, no colour or too few points.
    Cached in ctx.reports["spt_tree_trust"]."""
    if "spt_tree_trust" in ctx.reports:
        return ctx.reports["spt_tree_trust"].get("share")
    T = C.SPT_TRUST
    rep = {"share": None}
    pv, pb = ctx.probs.get("dales_veg"), ctx.probs.get("dales_building")
    if pv is not None and pb is not None and ctx.rgb is not None and "exg" in ctx.feats and ctx.hag is not None:
        sel = is_green(ctx) & (np.nan_to_num(ctx.hag, nan=-1.0) >= T["min_hag"])
        # a green roof is no tree: only rough, scattered surfaces count, else one green roof discredits SPT for the file
        if "scattering" in ctx.feats and "rough" in ctx.rasters:
            rough = np.nan_to_num(ctx.rasters["rough"].ravel()[ctx.cell], nan=0.0)
            sel &= (np.nan_to_num(ctx.feats["scattering"], nan=0.0) >= T["min_scatter"]) & (rough >= T["min_rough"])
        rep["points"] = int(sel.sum())
        if sel.sum() >= T["min_points"]:
            rep["share"] = round(float(np.mean(pv[sel] > pb[sel])), 3)
    rep["trusted"] = rep["share"] is not None and rep["share"] >= T["min_share"]
    ctx.reports["spt_tree_trust"] = rep
    return rep["share"]


def spt_sure_building(ctx: PipelineContext) -> np.ndarray:
    """Points SPT is sure are building, in a file where SPT has proven reliable on trees: the shape and
    colour release rules must not overrule these (Swiss pitched tile roofs look rough and tilted)."""
    m = ctx.feats.get("_spt_sure_bld")
    if m is not None:
        return m
    spt_tree_trust(ctx)
    pb, pv = ctx.probs.get("dales_building"), ctx.probs.get("dales_veg")
    if ctx.reports["spt_tree_trust"]["trusted"] and pb is not None:
        # SPT leans building (more likely building than vegetation, and at least bld_min)
        m = (np.asarray(pb) >= C.SPT_TRUST["bld_min"]) & (np.asarray(pb) > np.asarray(pv))
    else:
        m = np.zeros(ctx.n, bool)
    ctx.feats["_spt_sure_bld"] = m
    return m


def soft_green(ctx: PipelineContext) -> np.ndarray:
    """Mildly green points (green_relative >= VEG_SOFT_GREEN for the modality), cached. Catches dull and
    shaded crowns that miss the strict is_green bar; roofs and grey clutter stay far below it."""
    sg = ctx.feats.get("_soft_green")
    if sg is not None:
        return sg
    bar = C.VEG_SOFT_GREEN.get(ctx.modality) if isinstance(C.VEG_SOFT_GREEN, dict) else None
    spt_tree_trust(ctx)
    if bar is None or ctx.rgb is None or "exg" not in ctx.feats or ctx.reports["spt_tree_trust"]["trusted"]:
        sg = is_green(ctx)
    else:
        sg = is_green(ctx) | (np.nan_to_num(green_relative(ctx), nan=-1e9) >= bar)
        if "_not_leaf" in ctx.feats:
            sg &= ~ctx.feats["_not_leaf"]
    ctx.feats["_soft_green"] = sg
    return sg


def paint_score(ctx: PipelineContext) -> np.ndarray | None:
    """Negative vote for strongly saturated colour that is flat over ~1 m (tarps, cars, painted metal).
    Leaves are never that saturated and always show light/shade speckle. NaN = abstain."""
    if ctx.rgb is None:
        return None
    rgb = ctx.rgb.astype(np.float32)
    mx, mn = rgb.max(1), rgb.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    raised = (~ctx.is_ground) & (ctx.hag >= C.VEG_OBJ_MIN_HAG)
    if not raised.any():
        return None
    H, W = ctx.grid.shape
    c = ctx.cell[raised]
    n1 = np.bincount(c, minlength=H * W).astype(np.float64)
    s1 = np.bincount(c, weights=lum[raised], minlength=H * W)
    s2 = np.bincount(c, weights=lum[raised].astype(np.float64) ** 2, minlength=H * W)
    k = max(3, int(round(C.PAINT_WIN_M / ctx.grid.res)) | 1)
    N = ndimage.uniform_filter(n1.reshape(H, W), k)
    S1 = ndimage.uniform_filter(s1.reshape(H, W), k)
    S2 = ndimage.uniform_filter(s2.reshape(H, W), k)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = S2 / N - (S1 / N) ** 2
    lstd = np.sqrt(np.clip(np.nan_to_num(var, nan=0.0), 0, None)).ravel()[ctx.cell]
    roof = ctx.labels == C.CLS_BUILDING
    flat_ref = float(np.median(lstd[roof])) if roof.sum() > 100 else float(np.percentile(lstd[raised], 25))
    hit = raised & (sat > C.PAINT_MIN_SAT) & (lstd <= flat_ref)
    ctx.reports["paint_points"] = int(hit.sum())
    return np.where(hit, np.float32(C.PAINT_SCORE), np.float32(np.nan))


def compute_veg_scores(ctx: PipelineContext) -> None:
    """Fuse plant vs not-plant votes for every non-ground undecided point: ``feats["veg_total"]``."""
    mod = ctx.modality
    n = ctx.n
    t = (~ctx.is_ground) & (ctx.labels == 0)
    if C.REFEREE["enabled"]:
        # independent opinion: score accepted building points too, so the referee can compare
        t |= (~ctx.is_ground) & (ctx.labels == C.CLS_BUILDING)
    f, P, R = ctx.feats, ctx.probs, ctx.rasters
    VR = C.VEG_RAMPS

    def tgt(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        out = np.full(n, np.nan, np.float32)
        out[t] = a[t]
        return out

    if "ndvi" in f:
        green = ramp(f["ndvi"], VR["ndvi"][mod])
    elif "exg_rel" in f:
        green = ramp(green_relative(ctx), VR["exg_rel"][mod])
    else:
        green = None
    if green is not None and "_not_leaf" in f:
        green = np.where(f["_not_leaf"], np.minimum(green, 0.0), green)      # this colour is no plant colour here
    car_pt = np.where(ctx.grid.sample(R["car_like"], ctx.cell) > 0, C.CAR_SCORE, np.nan).astype(np.float32) \
        if "car_like" in R else None
    sam3_car = None
    if "sam3_car" in R:
        pc = ctx.grid.sample(R["sam3_car"], ctx.cell)
        sam3_car = np.where(pc > 0.5, -logit(pc), np.nan).astype(np.float32)
    struct = None
    if "dales_struct" in P:
        ps = P["dales_struct"]
        # green points abstain: on drone data SPT calls some lone trees "pole"
        struct = np.where((ps > 0.5) & ~is_green(ctx), -logit(ps), np.nan).astype(np.float32)
    # single-return files: a multi-return share of 0 everywhere says nothing about plants
    use_mr = mod == "airborne_lidar" and ctx.number_of_returns is not None \
        and float(np.mean(np.asarray(ctx.number_of_returns) > 1)) >= C.MULTI_RETURN_MIN_SHARE
    ctx.reports["veg_multi_return_used"] = bool(use_mr)
    paint = paint_score(ctx)
    from sptin_v4.vegetation.shape_first import shape_vote
    scores = {
        "scattering": tgt(ramp(f["scattering"], VR["scattering"][mod])),
        "multi_return": tgt(ramp(f["multi_return"], VR["multi_return"][mod])) if use_mr else None,
        "green": tgt(green),
        "texture": tgt(ramp(f["texture_rel"], VR["texture"][mod])) if "texture_rel" in f else None,
        # SPT may vote for plant on clearly green points but not against them: trained on airborne
        # lidar, it misses low drone hedges that are obviously green (Multan L hedge: green +1.5, SPT -2.0)
        # (drone data: also mildly green points; SPT calls most drone crowns building)
        "dales": tgt(np.where(soft_green(ctx), np.maximum(logit(P["dales_veg"]), 0.0), logit(P["dales_veg"])))
        if "dales_veg" in P else None,
        "flair": tgt(logit(P["flair_veg"])) if "flair_veg" in P else None,
        "car": tgt(car_pt),
        "sam3": tgt(logit(ctx.grid.sample(R["sam3_veg"], ctx.cell))) if "sam3_veg" in R else None,
        "sam3_car": tgt(sam3_car),
        "dales_struct": tgt(struct),
        "paint": tgt(paint),
        "shape": tgt(shape_vote(ctx)),
    }
    total, contrib = fuse(scores, weights_for(C.VEG_WEIGHTS, mod), C.VEG_PRIOR)
    if C.VEG_KEEP_CONTRIB:
        ctx.reports["veg_contrib"] = {k: v.astype(np.float16) for k, v in contrib.items()}
    ctx.feats["veg_total"] = np.where(t, total, np.nan).astype(np.float32)
    ctx.reports["veg_voters"] = sorted(contrib)
    logger.info("Vegetation voters: %s; %d target points, %.1f%% plant-like",
                sorted(contrib), int(t.sum()), 100.0 * float(np.mean(total[t] > 0)) if t.any() else 0.0)


def pole_columns(ctx: PipelineContext) -> np.ndarray:
    """Points of pylon / mast bodies under an SPT pole top (bool, length N). Empty without SPT."""
    out = np.zeros(ctx.n, bool)
    pp = ctx.probs.get("dales_pole")
    if pp is None or not C.POLE_COLUMNS_ENABLED:
        return out
    top = np.nan_to_num(pp, nan=0.0) > 0.5
    if not top.any():
        return out
    H, W = ctx.grid.shape
    cnt = np.bincount(ctx.cell[top], minlength=H * W).reshape(H, W)
    foot = cnt >= C.POLE_TOP_MIN_PTS
    if not foot.any():
        return out
    k = max(1, int(round(C.POLE_COLUMN_GROW_M / ctx.grid.res)))
    foot = ndimage.binary_dilation(foot, iterations=k)
    foot = ndimage.binary_fill_holes(foot)
    under = foot.ravel()[ctx.cell] & (ctx.hag >= C.POLE_COLUMN_MIN_HAG) & ~ctx.is_ground
    out = under & ~is_green(ctx)
    ctx.reports["pole_column_points"] = int(out.sum())
    return out


def decide_veg_objects(ctx: PipelineContext, tgt: np.ndarray, vt: np.ndarray) -> np.ndarray:
    """Plant (True) / not plant decision for the ``tgt`` points, made per object instead of per point.

    Raised points (HAG >= VEG_OBJ_MIN_HAG) are grouped into objects by connected top-view cells.
    Objects up to VEG_OBJ_WHOLE_MAX_M2 get one answer from the median vote of their raised points (a
    tree is all plant, a car all class 1). Larger objects (woods, hedge networks) are decided per
    cell from the share of plant votes in a VEG_OBJ_SMOOTH_M window, which removes speckle without
    letting one wood swallow a car park next to it. Low points in an object's cells follow it; low
    points elsewhere keep their own vote.
    """
    res = ctx.grid.res
    H, W = ctx.grid.shape
    point_veg = vt > 0
    out = point_veg & tgt
    raised = tgt & (ctx.hag >= C.VEG_OBJ_MIN_HAG)
    if not raised.any():
        return out
    occ = np.zeros(H * W, bool)
    occ[ctx.cell[raised]] = True
    lab, n = ndimage.label(occ.reshape(H, W), structure=np.ones((3, 3), int))
    if n == 0:
        return out
    lab_f = lab.ravel()
    obj = np.where(tgt, lab_f[ctx.cell], 0)
    # object median vote over its raised points
    r_idx = np.flatnonzero(raised)
    r_obj = obj[r_idx]
    order = np.argsort(r_obj, kind="stable")
    so, sv = r_obj[order], vt[r_idx][order]
    starts = np.searchsorted(so, np.arange(1, n + 1))
    ends = np.searchsorted(so, np.arange(1, n + 1), side="right")
    med = np.array([np.median(sv[a:b]) if b > a else np.nan for a, b in zip(starts, ends)])
    area = np.bincount(lab_f, minlength=n + 1)[1:] * res * res
    whole = area <= C.VEG_OBJ_WHOLE_MAX_M2
    # large objects: smoothed share of plant votes per cell
    big_cells = np.isin(lab, np.flatnonzero(~whole) + 1)
    if big_cells.any():
        votes = np.bincount(ctx.cell[raised], weights=point_veg[raised].astype(np.float64), minlength=H * W)
        cnt = np.bincount(ctx.cell[raised], minlength=H * W).astype(np.float64)
        w = max(3, int(round(C.VEG_OBJ_SMOOTH_M / res)) | 1)
        sv_ = ndimage.uniform_filter(np.where(big_cells.ravel(), votes, 0.0).reshape(H, W), size=w)
        sc_ = ndimage.uniform_filter(np.where(big_cells.ravel(), cnt, 0.0).reshape(H, W), size=w)
        cell_veg = (sv_ > 0.5 * sc_) & (sc_ > 0)
    else:
        cell_veg = np.zeros((H, W), bool)
    in_obj = obj > 0
    o = obj[in_obj] - 1
    dec = np.where(whole[o], med[o] > 0, cell_veg.ravel()[ctx.cell[in_obj]])
    from sptin_v4.vegetation.shape_first import sure_plant
    need = C.VEG_OBJ_MIN_GREEN_SHARE.get(ctx.modality) if isinstance(C.VEG_OBJ_MIN_GREEN_SHARE, dict) else None
    n_colour = 0
    if need and ctx.rgb is not None:
        # with real colour, a plant shows some green: an object with (almost) no green points is a wall,
        # block, pile or junk even when its shape looks rough
        gsh = np.bincount(r_obj, weights=(soft_green(ctx) | sure_plant(ctx))[r_idx].astype(np.float64), minlength=n + 1)[1:]
        gsh = gsh / np.maximum(np.bincount(r_obj, minlength=n + 1)[1:], 1)
        grey = gsh[o] < need
        n_colour = int((dec & grey).sum())
        dec = dec & ~grey
    out[in_obj] = dec
    ctx.reports["veg_objects"] = {"objects": int(n), "whole": int(whole.sum()), "large": int((~whole).sum()),
                                  "points_changed": int((out[tgt] != point_veg[tgt]).sum()),
                                  "not_green_points": n_colour}
    logger.info("Vegetation objects: %s", ctx.reports["veg_objects"])
    return out


def finalize_vegetation(ctx: PipelineContext) -> None:
    """Assign 3/4/5 (plants, by HAG) or 1 (everything else) to every undecided non-ground point."""
    rem = (~ctx.is_ground) & (ctx.labels == 0)
    hag = ctx.hag
    vt = np.nan_to_num(ctx.feats.get("veg_total", np.full(ctx.n, np.nan)), nan=-1.0)
    noise = rem & (hag < C.NOISE_LOW_HAG)
    tgt = rem & ~noise
    veg = decide_veg_objects(ctx, tgt, vt) if C.VEG_OBJECTS_ENABLED else tgt & (vt > 0)
    forced = ctx.feats.get("referee_plant")
    if forced is not None:
        veg |= tgt & forced        # crown patches the referee took out of buildings
    ctx.labels[noise] = C.CLS_UNCLASSIFIED
    ctx.labels[tgt & ~veg] = C.CLS_UNCLASSIFIED
    ctx.labels[veg & (hag < C.VEG_LOW_MAX_HAG)] = C.CLS_LOW_VEG
    ctx.labels[veg & (hag >= C.VEG_LOW_MAX_HAG) & (hag < C.VEG_MED_MAX_HAG)] = C.CLS_MED_VEG
    ctx.labels[veg & (hag >= C.VEG_MED_MAX_HAG)] = C.CLS_HIGH_VEG
    pc = pole_columns(ctx) & np.isin(ctx.labels, (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)) & rem
    ctx.labels[pc] = C.CLS_UNCLASSIFIED
    if pc.any():
        logger.info("Pylon/mast bodies under SPT pole tops: %d vegetation points -> class 1", int(pc.sum()))
