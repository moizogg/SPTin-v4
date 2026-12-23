"""A fence or wall is thin. Thick things that ended up as fence are taken out again (drone data with colour).

The fence step sees a raised object that is neither green nor a building; a red-leaved tree or a car whose
outline is broken by its neighbours falls into pieces that each look like a wall. Here the pieces are put
together again and measured as one object from above:

  * thick, tall, reddish, and SPT (where it is reliable in this file) is sure it is a plant -> vegetation
  * as wide, as long and as high as a car -> class 1 (there is no car class)

Everything else stays as the fence step left it.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _objects(ij: np.ndarray, cell_m: float):
    """Connected objects seen from above: label per point, and per object its widest spot (m)."""
    img = np.zeros(ij.max(0) + 5, bool)
    at = (ij[:, 0] + 2, ij[:, 1] + 2)
    img[at] = True
    img = ndimage.binary_closing(img, np.ones((3, 3), bool)) | img
    lab, n = ndimage.label(img, np.ones((3, 3), int))
    wide = ndimage.maximum(ndimage.distance_transform_edt(img), lab, np.arange(1, n + 1)) * 2 * cell_m
    return lab[at], np.r_[0.0, wide]


def release_thick_objects(ctx: PipelineContext, cls: np.ndarray) -> np.ndarray:
    K = C.THICK_NOT_FENCE
    rep = {"trees": 0, "tree_points": 0, "car_sized": 0, "car_points": 0}
    ctx.reports["thick_not_fence"] = rep
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        return cls
    from sptin_v4.vegetation.veg_engine import spt_tree_trust
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    fence = cls == C.CLS_FENCE
    if not fence.any():
        return cls
    out = cls.copy()
    ij = np.floor((ctx.xyz[:, :2] - ctx.xyz[:, :2].min(0)) / K["cell_m"]).astype(np.int64)

    # trees with red or purple leaves
    spt_tree_trust(ctx)
    pv = ctx.probs.get("dales_veg") if ctx.reports["spt_tree_trust"]["trusted"] else None
    if pv is not None:
        idx = np.flatnonzero(fence)
        lab, wide = _objects(ij[idx], K["cell_m"])
        rgb = ctx.rgb[idx].astype(np.float64)
        red = (rgb[:, 0] - rgb[:, 1]) / np.maximum(rgb.sum(1), 1.0)
        for i in np.flatnonzero(wide >= K["tree_min_wide_m"]):
            q = idx[lab == i]
            if (len(q) >= K["min_points"] and np.percentile(hag[q], 98) >= K["tree_min_top_m"]
                    and np.median(red[lab == i]) >= K["tree_min_red"] and np.mean(pv[q]) >= K["tree_min_spt"]):
                h = hag[q]
                out[q] = np.where(h < C.VEG_LOW_MAX_HAG, C.CLS_LOW_VEG, np.where(h < C.VEG_MED_MAX_HAG, C.CLS_MED_VEG, C.CLS_HIGH_VEG))
                rep["trees"] += 1
                rep["tree_points"] += len(q)

    # trees of any colour (autumn), also where they touch a wall: the parts of a fence that are wide, high and shaped
    # like the file's green trees, with SPT agreeing
    from sptin_v4.vegetation.shape_first import sure_plant
    idx = np.flatnonzero(out == C.CLS_FENCE)
    plant = sure_plant(ctx)[idx]
    if plant.any():
        S, cell = C.SHAPE_FIRST, K["cell_m"]
        shape = tuple(ij.max(0) + 1)
        flat = ij[idx, 0] * shape[1] + ij[idx, 1]
        cells = lambda m: np.bincount(flat[m], minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32)
        w = int(round(S["tree_window_m"] / cell)) | 1
        n_all, n_plant = cells(np.ones(len(idx), bool)), cells(plant)
        soft = lambda a: ndimage.uniform_filter(a, w)
        img = (n_all > 0) & (soft(n_plant) >= S["tree_share"] * np.maximum(soft(n_all), 1e-6))
        k = max(1, int(round(K["tree_min_wide_m"] / 2 / cell)))
        disk = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
        core = ndimage.binary_opening(ndimage.binary_closing(np.pad(img, 2 * k), np.ones((3, 3), bool)), disk)
        lab, n = ndimage.label(ndimage.binary_dilation(core, np.ones((3, 3), bool), iterations=2)[2 * k:-2 * k, 2 * k:-2 * k])
        of = np.where(img, lab, 0).ravel()[flat]
        if n:
            top = ndimage.labeled_comprehension(hag[idx], of, np.arange(n + 1), lambda v: np.percentile(v, 98), float, 0.0)
            ok = (top >= K["tree_min_top_m"]) & (np.bincount(of, minlength=n + 1) >= K["min_points"])
            ok[0] = False
            q = idx[ok[of]]
            h = hag[q]
            out[q] = np.where(h < C.VEG_LOW_MAX_HAG, C.CLS_LOW_VEG, np.where(h < C.VEG_MED_MAX_HAG, C.CLS_MED_VEG, C.CLS_HIGH_VEG))
            rep.update(any_colour_trees=int(ok.sum()), any_colour_points=len(q))

    # cars: fence pieces together with the unclassified rest of the same object
    idx = np.flatnonzero(((out == C.CLS_FENCE) | (out == C.CLS_UNCLASSIFIED)) & ~ctx.is_ground & (hag >= 0.2))
    if idx.size:
        lab, wide = _objects(ij[idx], K["cell_m"])
        n_f = np.bincount(lab[out[idx] == C.CLS_FENCE], minlength=len(wide))
        for i in np.flatnonzero((wide >= K["car_min_wide_m"]) & (wide <= K["car_max_wide_m"]) & (n_f > 0)):
            q = idx[lab == i]
            p = ctx.xyz[q, :2] - ctx.xyz[q, :2].mean(0)
            axes = np.linalg.eigh(p.T @ p)[1]
            size = np.ptp(np.percentile(p @ axes, [1, 99], axis=0), axis=0)
            top = np.percentile(hag[q], 98)
            if (len(q) >= K["min_points"] and size.max() <= K["car_max_len_m"] and size.max() >= K["car_min_len_m"]
                    and K["car_min_top_m"] <= top <= K["car_max_top_m"]):
                f = q[out[q] == C.CLS_FENCE]
                out[f] = C.CLS_UNCLASSIFIED
                rep["car_sized"] += 1
                rep["car_points"] += len(f)
    logger.info("Thick objects taken out of the fences: %s", rep)
    return out
