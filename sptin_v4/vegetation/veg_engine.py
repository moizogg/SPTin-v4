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
        lut = np.zeros(n + 1, np.uint8)
        lut[1:][ok] = 1
        car = lut[labels]
        ctx.reports["n_car_like"] = int(ok.sum())
    else:
        ctx.reports["n_car_like"] = 0
    R["car_like"] = car


def compute_veg_scores(ctx: PipelineContext) -> None:
    """Fuse plant vs not-plant votes for every non-ground undecided point: ``feats["veg_total"]``."""
    mod = ctx.modality
    n = ctx.n
    t = (~ctx.is_ground) & (ctx.labels == 0)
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
        green = ramp(f["exg_rel"], VR["exg_rel"][mod])
    else:
        green = None
    car_pt = np.where(ctx.grid.sample(R["car_like"], ctx.cell) > 0, C.CAR_SCORE, np.nan).astype(np.float32) \
        if "car_like" in R else None
    sam3_car = None
    if "sam3_car" in R:
        pc = ctx.grid.sample(R["sam3_car"], ctx.cell)
        sam3_car = np.where(pc > 0.5, -logit(pc), np.nan).astype(np.float32)
    struct = None
    if "dales_struct" in P:
        ps = P["dales_struct"]
        struct = np.where(ps > 0.5, -logit(ps), np.nan).astype(np.float32)
    # single-return files: a multi-return share of 0 everywhere says nothing about plants
    use_mr = mod == "airborne_lidar" and ctx.number_of_returns is not None \
        and float(np.mean(np.asarray(ctx.number_of_returns) > 1)) >= C.MULTI_RETURN_MIN_SHARE
    ctx.reports["veg_multi_return_used"] = bool(use_mr)
    scores = {
        "scattering": tgt(ramp(f["scattering"], VR["scattering"][mod])),
        "multi_return": tgt(ramp(f["multi_return"], VR["multi_return"][mod])) if use_mr else None,
        "green": tgt(green),
        "texture": tgt(ramp(f["texture_rel"], VR["texture"][mod])) if "texture_rel" in f else None,
        "dales": tgt(logit(P["dales_veg"])) if "dales_veg" in P else None,
        "flair": tgt(logit(P["flair_veg"])) if "flair_veg" in P else None,
        "car": tgt(car_pt),
        "sam3": tgt(logit(ctx.grid.sample(R["sam3_veg"], ctx.cell))) if "sam3_veg" in R else None,
        "sam3_car": tgt(sam3_car),
        "dales_struct": tgt(struct),
    }
    total, contrib = fuse(scores, weights_for(C.VEG_WEIGHTS, mod), C.VEG_PRIOR)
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
    f = ctx.feats
    green = np.zeros(ctx.n, bool)
    if "ndvi" in f:
        green |= np.nan_to_num(f["ndvi"], nan=-1.0) > C.POLE_GREEN_NDVI
    if "exg_rel" in f:
        green |= np.nan_to_num(f["exg_rel"], nan=-1e9) > C.POLE_GREEN_EXG
    out = under & ~green
    ctx.reports["pole_column_points"] = int(out.sum())
    return out


def finalize_vegetation(ctx: PipelineContext) -> None:
    """Assign 3/4/5 (plants, by HAG) or 1 (everything else) to every undecided non-ground point."""
    rem = (~ctx.is_ground) & (ctx.labels == 0)
    hag = ctx.hag
    vt = np.nan_to_num(ctx.feats.get("veg_total", np.full(ctx.n, np.nan)), nan=-1.0)
    noise = rem & (hag < C.NOISE_LOW_HAG)
    veg = rem & ~noise & (vt > 0)
    ctx.labels[noise] = C.CLS_UNCLASSIFIED
    ctx.labels[rem & ~noise & ~veg] = C.CLS_UNCLASSIFIED
    ctx.labels[veg & (hag < C.VEG_LOW_MAX_HAG)] = C.CLS_LOW_VEG
    ctx.labels[veg & (hag >= C.VEG_LOW_MAX_HAG) & (hag < C.VEG_MED_MAX_HAG)] = C.CLS_MED_VEG
    ctx.labels[veg & (hag >= C.VEG_MED_MAX_HAG)] = C.CLS_HIGH_VEG
    pc = pole_columns(ctx) & np.isin(ctx.labels, (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)) & rem
    ctx.labels[pc] = C.CLS_UNCLASSIFIED
    if pc.any():
        logger.info("Pylon/mast bodies under SPT pole tops: %d vegetation points -> class 1", int(pc.sum()))
