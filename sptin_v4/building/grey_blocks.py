"""Large, high, flat and grey: that is a building, whatever its outline looks like (drone data with colour).

Roofs with terraces, beams or solar racks, and roofs cut by the edge of the scan, have a ragged outline, and
the outline, texture and SPT votes together can outvote the flat surface. In a file whose trees are green, a
tree never looks like this: the rejected plants measured are clearly green, the rejected houses are not.
Works on the building candidates, before the points are assigned. The step stays off when SPT cannot be relied
on in this file or its trees are not mostly green (winter, dry season).
"""
from __future__ import annotations

import logging

import numpy as np

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def in_grey_block(ctx: PipelineContext) -> np.ndarray:
    """Non-green points of the accepted blocks: the later crown checks leave these alone."""
    m = ctx.feats.get("_grey_block")
    return np.zeros(ctx.n, bool) if m is None else m


def accept_grey_blocks(ctx: PipelineContext, cands, total: np.ndarray) -> np.ndarray:
    """Raise the total of such candidates to a clear yes; returns the new totals."""
    from sptin_v4.vegetation.veg_engine import is_green, spt_tree_trust
    K = C.GREY_BLOCKS
    rep = {"accepted": 0}
    ctx.reports["grey_blocks"] = rep
    need = ("exg_rel_mean", "pt_planar_frac", "pt_normal_disp")
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None or any(k not in cands for k in need):
        return total
    spt_tree_trust(ctx)
    if not ctx.reports["spt_tree_trust"]["trusted"]:
        rep["skipped"] = "SPT not reliable on this file's trees"
        return total
    pv = np.asarray(ctx.probs["dales_veg"], np.float32)
    tree = (pv >= 0.9) & (np.nan_to_num(ctx.hag, nan=0.0) >= 2.0)
    rep["green_share_of_trees"] = round(float(is_green(ctx)[tree].mean()), 3) if tree.any() else 0.0
    if rep["green_share_of_trees"] < K["min_green_trees"]:
        rep["skipped"] = "trees are not green in this file"
        return total
    a = lambda k: cands[k].to_numpy(np.float64)
    hit = ((total <= 0) & (a("area_m2") >= K["min_area_m2"]) & (a("height_med") >= K["min_height_m"])
           & (a("exg_rel_mean") <= K["max_exg"]) & (a("pt_planar_frac") >= K["min_planar"])
           & (a("pt_normal_disp") <= K["max_disp"]) & (a("min_width_m") >= K["min_width_m"]))
    if not hit.any():
        return total
    # a red-leaved crown is not green either: reddish and SPT sure of a plant -> leave it
    cand = ctx.rasters["cand_label"].ravel()[ctx.cell]
    ids = cands.index.to_numpy()
    for i in np.flatnonzero(hit):
        q = np.flatnonzero((cand == ids[i]) & ~ctx.is_ground)
        rgb = ctx.rgb[q].astype(np.float64)
        red = np.median((rgb[:, 0] - rgb[:, 1]) / np.maximum(rgb.sum(1), 1.0)) if q.size else 0.0
        if red >= C.THICK_NOT_FENCE["tree_min_red"] and pv[q].mean() >= C.THICK_NOT_FENCE["tree_min_spt"]:
            hit[i] = False
    out = np.array(total, copy=True)
    out[hit] = K["total"]
    on = np.zeros(int(ctx.rasters["cand_label"].max()) + 1, bool)
    on[ids[hit]] = True
    ctx.feats["_grey_block"] = on[cand] & ~is_green(ctx)
    rep["accepted"] = int(hit.sum())
    rep["area_m2"] = round(float(a("area_m2")[hit].sum()), 1)
    logger.info("Large grey flat blocks accepted as buildings: %s", rep)
    return out
