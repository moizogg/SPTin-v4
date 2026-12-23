"""Roofs built into a hillside (garages, terrace houses): level with the ground behind, a wall's drop in front.

The ground filter walks onto such a roof from the hill side, so it comes out as ground. A slab is taken as a roof
when all of this holds: it is level and even, compact, not green, and along a good part of its edge everything drops
by a storey within 1.5 m. Lawns above a retaining wall have the same shape, green is what tells them apart, so the
step only runs in hilly drone files with colour whose trees are green. A paved terrace above a high wall
cannot be told from a roof this way and becomes building too.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _box_share(p: np.ndarray, cell: float) -> float:
    """Area of the cells over the area of the smallest box around them."""
    best = np.inf
    for t in np.linspace(0, np.pi / 2, 31):
        a, b = np.cos(t), np.sin(t)
        best = min(best, (np.ptp(p @ [a, b]) + cell) * (np.ptp(p @ [-b, a]) + cell))
    return len(p) * cell * cell / best


def claim_slope_roofs(ctx: PipelineContext, cls: np.ndarray) -> np.ndarray:
    from sptin_v4.vegetation.veg_engine import is_green
    K, rep = C.SLOPE_ROOFS, {"roofs": 0, "points": 0}
    ctx.reports["slope_roofs"] = rep
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        return cls
    steep = (ctx.reports.get("steep_ground") or {}).get("slope")
    if steep is None or steep < C.STEEP_GROUND["min_terrain_slope"]:
        rep["skipped"] = "not a hilly file"
        return cls
    tree = (cls == C.CLS_HIGH_VEG)
    share = float(is_green(ctx)[tree].mean()) if tree.sum() >= 2000 else 0.0
    rep["green_share_of_trees"] = round(share, 3)
    if share < K["min_green_trees"]:
        rep["skipped"] = "trees are not reliably green in this file"
        return cls

    c = K["cell_m"]
    xyz = ctx.xyz - ctx.xyz.min(0)
    rgb = ctx.rgb.astype(np.float32)
    rgb = rgb / max(np.percentile(rgb, 99.5), 1) * 255
    ij = np.floor(xyz[:, :2] / c).astype(np.int64)
    shape = tuple(ij.max(0) + 1)
    n = shape[0] * shape[1]
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    g = np.flatnonzero(cls == C.CLS_GROUND)
    cnt = np.bincount(flat[g], minlength=n)
    mean = lambda v: np.where(cnt > 0, np.bincount(flat[g], weights=v, minlength=n) / np.maximum(cnt, 1), np.nan)
    z = mean(xyz[g, 2])
    even = np.sqrt(np.maximum(mean((xyz[g, 2] - z[flat[g]]) ** 2), 0)) < K["max_spread_m"]
    z = z.reshape(shape)
    green = mean(2 * rgb[g, 1] - rgb[g, 0] - rgb[g, 2]).reshape(shape)
    low = np.full(n, np.inf)
    np.minimum.at(low, flat, xyz[:, 2])
    low = low.reshape(shape)
    ok = np.isfinite(z) & even.reshape(shape) & (cnt.reshape(shape) >= 3)
    # neighbours belong together while they are level with each other
    zz = np.where(ok, z, np.nan)
    link = np.zeros((2 * shape[0] - 1, 2 * shape[1] - 1), bool)
    link[::2, ::2] = ok
    link[1::2, ::2] = np.abs(np.diff(zz, axis=0)) < K["max_step_m"]
    link[::2, 1::2] = np.abs(np.diff(zz, axis=1)) < K["max_step_m"]
    lab = ndimage.label(link)[0][::2, ::2]
    big = np.bincount(lab.ravel()) * c * c >= K["min_m2"] * 0.8
    big[0] = False
    out, near, box = cls.copy(), int(round(K["look_m"] / c)), np.ones((3, 3), bool)
    done = np.zeros(shape, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if not big[i]:
            continue
        pad = near + 8
        sl = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
        q = ndimage.binary_closing(np.pad(lab[sl] == i, 2), box)[2:-2, 2:-2]
        parts, m = ndimage.label(ndimage.binary_opening(q, np.ones((5, 5), bool)))
        zs, gs, ls = z[sl], green[sl], low[sl]
        for j in range(1, m + 1):
            r = parts == j
            u = np.argwhere(r & np.isfinite(zs))
            if not K["min_m2"] <= r.sum() * c * c <= K["max_m2"] or (r & done[sl]).any():
                continue
            A = np.c_[u * c, np.ones(len(u))]
            fit = np.linalg.lstsq(A, zs[u[:, 0], u[:, 1]], rcond=None)[0]
            if np.hypot(fit[0], fit[1]) > K["max_slope"] or np.nanmean(gs[r]) > K["max_green"]:
                continue
            level = float(np.median(zs[u[:, 0], u[:, 1]]))
            edge = ndimage.binary_dilation(r, box) & ~r
            around = ndimage.minimum_filter(np.where(r, np.inf, ls), 2 * near + 1)[edge]
            drop = float((level - around >= K["min_drop_m"]).mean())
            fill = _box_share(u * c, c)
            if drop < K["min_drop_share"] or fill < K["min_box_share"]:
                continue
            # the whole slab: everything level with it and connected, without green
            plane = fit[2] + fit[0] * c * np.arange(r.shape[0])[:, None] + fit[1] * c * np.arange(r.shape[1])[None]
            same = (np.abs(zs - plane) < K["same_level_m"]) & (np.nan_to_num(gs, nan=0.0) <= K["max_green"])
            same = ndimage.binary_opening(ndimage.binary_closing(np.pad(same | r, 2), box)[2:-2, 2:-2], box) | r
            grown = ndimage.binary_propagation(r, mask=same)
            if grown.sum() * c * c > K["max_m2"]:          # runs on into a street or yard: a terrace, not a roof
                continue
            done[sl] |= grown
            full = np.zeros(shape, bool)
            full[sl] = grown
            zp = np.zeros(shape)
            zp[sl] = plane
            on = full.ravel()[flat]
            above = xyz[:, 2] - zp.ravel()[flat]
            take = on & np.isin(cls, (C.CLS_GROUND, C.CLS_UNCLASSIFIED, C.CLS_FENCE)) & (np.abs(above) < 1.5)
            # the wall under its edge
            rim = np.zeros(shape, bool)
            rim[sl] = ndimage.binary_dilation(grown, box) & ~grown
            wall = rim.ravel()[flat] & np.isin(cls, (C.CLS_GROUND, C.CLS_UNCLASSIFIED)) & (xyz[:, 2] < level - 0.3) \
                & (xyz[:, 2] > low.ravel()[flat] + 0.5) & ((level - low).ravel()[flat] >= K["min_drop_m"])
            out[take | wall] = C.CLS_BUILDING
            rep["roofs"] += 1
            rep["points"] += int((take | wall).sum())
            rep.setdefault("places", []).append({
                "x": round(float(xyz[on, 0].mean() + ctx.xyz[:, 0].min()), 1), "y": round(float(xyz[on, 1].mean() + ctx.xyz[:, 1].min()), 1),
                "m2": round(float(grown.sum() * c * c), 1), "drop_share": round(drop, 2), "green": round(float(np.nanmean(gs[r])), 1)})
    logger.info("Roofs built into the slope: %s", rep)
    return out
