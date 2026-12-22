"""Parked cars in drone data: found as whole objects before the fence step, class 1 (there is no car class).

A car's roof and flanks were judged separately: thin parts became fence, the rest vegetation. SPT, trained on
laser data, does not see cars in drone clouds. Shape does: a solid, free-standing, non-green box of car size.
Walls are too thin, hedges and bushes too green, sheds and houses too tall. Anything in doubt is left alone.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _box(P: np.ndarray, res: float):
    """Smallest rectangle around cell centres (metres): area, long side, short side."""
    best = (np.inf, 0.0, 0.0)
    for t in np.radians(np.arange(0, 90, 3)):
        u = P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        # a turned square cell is wider than its side
        e = np.ptp(u, axis=0) + res * (abs(np.cos(t)) + abs(np.sin(t))) * 0.9
        if e.prod() < best[0]:
            best = (float(e.prod()), float(e.max()), float(e.min()))
    return best


def detect_parked_cars(ctx: PipelineContext) -> None:
    from sptin_v4.vegetation.veg_engine import is_green
    K = C.CARS
    rep = {"cars": 0, "points": 0, "list": []}
    ctx.reports["parked_cars"] = rep
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        return
    x, y = ctx.xyz[:, 0] - ctx.grid.x0, ctx.xyz[:, 1] - ctx.grid.y0
    spacing = float(np.sqrt(np.unique(ctx.cell).size * ctx.grid.res ** 2 / ctx.n))
    if spacing > K["max_spacing_m"]:
        rep["skipped"] = f"points {spacing:.2f} m apart: too thin to tell a car"
        return
    res = max(K["cell_m"], 1.6 * spacing)
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    free = ~ctx.is_ground & np.isin(ctx.labels, (C.CLS_UNDECIDED, C.CLS_BUILDING))
    W, H = int(x.max() / res) + 2, int(y.max() / res) + 2
    cell = np.maximum(y / res, 0).astype(np.int64) * W + np.maximum(x / res, 0).astype(np.int64)
    raised = ~ctx.is_ground & (hag >= K["min_hag_m"])
    green = is_green(ctx)
    top = np.zeros(W * H)
    np.maximum.at(top, cell[raised], hag[raised])
    top = top.reshape(H, W)
    n_up = np.bincount(cell[raised], minlength=W * H).reshape(H, W)
    n_ok = np.bincount(cell[raised & free & ~green], minlength=W * H).reshape(H, W)
    occ = (n_ok > 0) & (n_ok >= 0.5 * n_up) & (top <= K["max_top_m"] + 0.2)
    occ = ndimage.binary_closing(np.pad(occ, 2), structure=np.ones((3, 3), bool))[2:-2, 2:-2]
    occ = ndimage.binary_fill_holes(occ) & (top <= K["max_top_m"] + 0.2)
    k = max(1, int(round(K["open_m"] / 2 / res)))      # cuts off walls, mirrors, a bush touching the bumper
    disk = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k + 0.2
    comp, n = ndimage.label(ndimage.binary_opening(occ, structure=disk))
    car = np.zeros((H, W), bool)
    r1, r2 = max(1, int(round(0.3 / res))), max(2, int(round(0.9 / res)))
    for i, sl in enumerate(ndimage.find_objects(comp), 1):
        yy, xx = np.nonzero(comp[sl] == i)
        area = yy.size * res * res
        if not K["min_len_m"] * K["min_wid_m"] * 0.6 <= area <= K["max_len_m"] * K["max_wid_m"]:
            continue
        box, length, width = _box(np.c_[xx, yy] * res, res)
        big = tuple(slice(max(s.start - r2 - 1, 0), s.stop + r2 + 1) for s in sl)
        m = comp[big] == i
        t = top[big]
        high = float(np.percentile(t[m], 95))
        ring = ndimage.binary_dilation(m, iterations=r2) & ~ndimage.binary_dilation(m, iterations=r1)
        clear = float((t[ring] < K["min_hag_m"]).mean()) if ring.any() else 0.0
        if not (K["min_len_m"] <= length <= K["max_len_m"] and K["min_wid_m"] <= width <= K["max_wid_m"]
                and area >= K["min_fill"] * box and K["min_top_m"] <= high <= K["max_top_m"]
                and float(np.median(t[m])) >= K["min_median_m"] and clear >= K["min_clear"]):
            continue
        car[big] |= ndimage.binary_dilation(m, iterations=r1) & (t <= high + 0.3)
        rep["cars"] += 1
        if len(rep["list"]) < 50:
            rep["list"].append({"x": round(float(ctx.grid.x0 + (sl[1].start + xx.mean() + .5) * res), 1),
                                "y": round(float(ctx.grid.y0 + (sl[0].start + yy.mean() + .5) * res), 1),
                                "size_m": [round(length, 1), round(width, 1), round(high, 1)], "clear": round(clear, 2)})
    take = free & car.ravel()[cell]
    ctx.labels[take] = C.CLS_UNCLASSIFIED
    if take.any():
        # the clean-up step leaves car-shaped cells alone, and fences must not see a building there
        for name, v in (("car_like", 1), ("bldg_final", 0)):
            if name in ctx.rasters:
                r = ctx.rasters[name].copy().ravel()
                r[ctx.cell[take]] = v
                ctx.rasters[name] = r.reshape(ctx.grid.shape)
    rep["points"] = int(take.sum())
    logger.info("Parked cars: %d, %d points", rep["cars"], rep["points"])
