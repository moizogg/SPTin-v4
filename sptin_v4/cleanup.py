"""Tidy class 1 after vegetation is final.

Class 1 should hold real clutter (cars, piles, cots, wires, rubble). Two kinds of leftovers are not clutter:

  * scraps: small class-1 pieces stuck to a building and not taller than its roof (smeared roof edges,
    ledges, wall stubs) -> join the building (6);
  * blocks: standalone class-1 objects that can hold a roof (a 2 m disk fits), stand at least
    TIDY_BLOCK_MIN_H high and have a flat top (small sheds, store rooms, water tanks) -> building (6).
    Car-shaped objects and anything at the scan's cut edge are left alone.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger(__name__)


def tidy_unclassified(ctx: PipelineContext) -> None:
    if not C.TIDY_ENABLED:
        return
    g = ctx.grid
    H, W = g.shape
    n_cells = H * W
    res = g.res
    lab = ctx.labels
    cell = ctx.cell
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    one = (lab == C.CLS_UNCLASSIFIED) & ~ctx.is_ground
    if not one.any():
        return

    def top_of(mask):
        t = np.full(n_cells, -np.inf)
        np.maximum.at(t, cell[mask], hag[mask])
        return t.reshape(H, W)

    occ1 = np.bincount(cell[one], minlength=n_cells).reshape(H, W) > 0
    t1 = top_of(one)
    bpts = lab == C.CLS_BUILDING
    bcell = np.bincount(cell[bpts], minlength=n_cells).reshape(H, W) > 0
    troof = top_of(bpts)
    car = ctx.rasters.get("car_like")
    car = (car > 0) if car is not None else np.zeros((H, W), bool)
    nopts = np.bincount(cell, minlength=n_cells).reshape(H, W) == 0
    lo, _ = ndimage.label(nopts)
    bid = np.unique(np.concatenate([lo[0], lo[-1], lo[:, 0], lo[:, -1]]))
    outside = ndimage.binary_dilation(np.isin(lo, bid[bid > 0]), iterations=max(1, int(round(1.5 / res))))

    comp, k = ndimage.label(occ1, structure=np.ones((3, 3), bool))
    if not k:
        return
    ids = np.arange(1, k + 1)
    area = ndimage.sum(occ1, comp, ids) * res * res
    t1f = np.where(np.isfinite(t1), t1, 0.0)
    h_med = ndimage.median(t1f, comp, ids)
    h_lo = ndimage.labeled_comprehension(t1f, comp, ids, lambda v: np.percentile(v, 50), float, 0.0)
    h_hi = ndimage.labeled_comprehension(t1f, comp, ids, lambda v: np.percentile(v, 90), float, 0.0)
    near_b = ndimage.binary_dilation(bcell, iterations=max(1, int(round(C.TIDY_TOUCH_M / res))))
    touch = ndimage.mean(near_b.astype(float), comp, ids)
    # roof height next to each piece
    roof_near = ndimage.maximum_filter(np.where(np.isfinite(troof), troof, -1.0), size=2 * max(1, int(round(C.TIDY_TOUCH_M / res))) + 1)
    roof_h = ndimage.median(roof_near, comp, ids)
    carf = ndimage.mean(car.astype(float), comp, ids)
    cutf = ndimage.mean(outside.astype(float), comp, ids)
    r = max(1, int(np.ceil((C.TIDY_BLOCK_DISK_M / res - 1) / 2)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    roofable = ndimage.binary_opening(occ1, structure=(xx ** 2 + yy ** 2) <= r * r + 0.5)
    roofable_f = ndimage.mean(roofable.astype(float), comp, ids)

    scrap = (area < C.TIDY_SCRAP_MAX_AREA_M2) & (touch >= 0.5) & (h_med <= roof_h + C.TIDY_SCRAP_ABOVE_ROOF_M) & (roof_h > 0)
    block = (~scrap & (area >= C.TIDY_BLOCK_MIN_AREA_M2) & (roofable_f >= 0.3) & (h_med >= C.TIDY_BLOCK_MIN_H)
             & (h_hi - h_med <= C.TIDY_BLOCK_MAX_TOP_RANGE_M) & (h_med <= C.TIDY_BLOCK_MAX_H)
             & (carf < 0.3) & (cutf < 0.5))
    to_b = np.zeros(k + 1, bool)
    to_b[1:] = scrap | block
    pc = comp.ravel()[cell]
    sel = one & to_b[pc]
    lab[sel] = C.CLS_BUILDING
    ctx.reports["tidy_unclassified"] = {"scraps": int(scrap.sum()), "blocks": int(block.sum()),
                                        "points_to_building": int(sel.sum()),
                                        "class1_left": int(((lab == C.CLS_UNCLASSIFIED) & ~ctx.is_ground).sum())}
    logger.info("Tidy class 1: %s", ctx.reports["tidy_unclassified"])
