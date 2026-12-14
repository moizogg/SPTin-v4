"""Final class assembly: ground, light smoothing between unclassified and vegetation, checks."""

from __future__ import annotations

import logging

import numpy as np
from scipy.spatial import cKDTree

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")

_VEG = 3  # working code for "any vegetation" during smoothing


def _smooth_unclassified_vs_veg(ctx: PipelineContext, lab: np.ndarray) -> np.ndarray:
    """kNN majority filter, only between class 1 and vegetation; classes 2, 6, 20 never change."""
    work = lab.copy()
    work[np.isin(work, (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG))] = _VEG
    sel = np.flatnonzero(np.isin(work, (C.CLS_UNCLASSIFIED, _VEG)))
    if sel.size <= C.SMOOTH_K:
        return lab
    pts = ctx.xyz[sel] - ctx.offset
    tree = cKDTree(pts)
    for _ in range(C.SMOOTH_ITERS):
        cur = work[sel]
        new = cur.copy()
        for s in range(0, sel.size, C.CHUNK_POINTS):
            e = min(s + C.CHUNK_POINTS, sel.size)
            _, nn = tree.query(pts[s:e], k=C.SMOOTH_K + 1, workers=-1)
            nb = cur[nn[:, 1:]]
            n_veg = (nb == _VEG).sum(axis=1)
            n_unc = C.SMOOTH_K - n_veg
            blk = new[s:e]
            blk[(n_veg >= C.SMOOTH_MIN_AGREE)] = _VEG
            blk[(n_unc >= C.SMOOTH_MIN_AGREE)] = C.CLS_UNCLASSIFIED
            new[s:e] = blk
        changed = int((new != cur).sum())
        work[sel] = new
        logger.info("Smoothing: %d points changed between unclassified and vegetation", changed)
    out = lab.copy()
    out[sel] = work[sel]
    v = out == _VEG
    h = ctx.hag
    out[v & (h < C.VEG_LOW_MAX_HAG)] = C.CLS_LOW_VEG
    out[v & (h >= C.VEG_LOW_MAX_HAG) & (h < C.VEG_MED_MAX_HAG)] = C.CLS_MED_VEG
    out[v & (h >= C.VEG_MED_MAX_HAG)] = C.CLS_HIGH_VEG
    return out


def assemble(ctx: PipelineContext) -> np.ndarray:
    """Return the final uint8 classification (length N)."""
    lab = ctx.labels.copy()
    lab[ctx.is_ground] = C.CLS_GROUND
    undecided = int((lab == C.CLS_UNDECIDED).sum())
    if undecided:
        raise RuntimeError(f"{undecided} points are still undecided (class 0): bug in an earlier stage")
    if C.SMOOTH_ITERS > 0:
        lab = _smooth_unclassified_vs_veg(ctx, lab)
    bad = ~np.isin(lab, C.ALLOWED_OUTPUT_CLASSES)
    if bad.any():
        raise RuntimeError(f"classes outside {C.ALLOWED_OUTPUT_CLASSES}: {np.unique(lab[bad])}")
    ctx.reports["class_share"] = {int(c): round(float(np.mean(lab == c)), 5) for c in C.ALLOWED_OUTPUT_CLASSES}
    return lab
