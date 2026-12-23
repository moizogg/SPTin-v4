"""Fences and freestanding walls (class 20).

Detector: a vectorized port of the V3.3 GOAT engine's invariants (thin, straight within a 2.25 m
window, uniform top height, reaching the ground, open sky above / away from buildings), computed
with FFT convolutions on the raster grid instead of a per-cell Python loop.

Decision per wall segment: long and tall enough; not a building wall or parapet (roof on its side);
not a hedge (thick + green or porous), with DALES's fence class as supporting evidence.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize
from skimage.transform import probabilistic_hough_line

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.fuser import fuse, logit, weights_for

logger = logging.getLogger("sptin_v4")


def _disk(radius_cells: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius_cells:radius_cells + 1, -radius_cells:radius_cells + 1]
    return ((xx * xx + yy * yy) <= radius_cells * radius_cells).astype(np.float64)


def _conv(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    return fftconvolve(a, k, mode="same")


def fence_candidates(ctx: PipelineContext) -> np.ndarray:
    """Candidate points for walls/fences, with the V3.3 GOAT shields applied BEFORE any shape test:
    no green points, no fluffy plant volumes, nothing just beside a roof. Without these shields the
    width/straightness tests also see the bushes and trees touching a wall (the v4 port's failure)."""
    hag = ctx.hag
    cand = ((~ctx.is_ground) & (ctx.labels == 0)
            & (hag >= C.FENCE_CAND_MIN_HAG) & (hag <= C.FENCE_CAND_MAX_HAG))
    f = ctx.feats
    shield_on = C.FENCE_FOLIAGE_SHIELD[ctx.modality] if isinstance(C.FENCE_FOLIAGE_SHIELD, dict) else C.FENCE_FOLIAGE_SHIELD
    if shield_on:
        if "exg" in f and np.isfinite(f["exg"]).any():
            cand &= ~(np.nan_to_num(f["exg"], nan=-1.0) >= C.FENCE_SHIELD_EXG)
        vt = f.get("veg_total")
        if vt is not None and "scattering" in f:
            fluffy = (np.nan_to_num(f["scattering"], nan=0.0) >= C.FENCE_SHIELD_SCATTER) \
                & (np.nan_to_num(vt, nan=-9.0) >= C.FENCE_SHIELD_PLANT)
            cand &= ~fluffy
    bf = ctx.rasters.get("bldg_final")
    shield_n = 0
    if bf is not None and bf.any():
        shield = ndimage.distance_transform_edt(bf == 0) * ctx.grid.res <= C.FENCE_ROOF_SHIELD_M
        shield_n = int((cand & shield.ravel()[ctx.cell]).sum())
        cand &= ~shield.ravel()[ctx.cell]
    ctx.reports["fence_candidates"] = {"points": int(cand.sum()), "near_roof_removed": shield_n}
    return cand


def _per(v, mod: str):
    """A setting that may be given per sensor ({modality: value}) or as one value."""
    return v.get(mod) if isinstance(v, dict) else v


def _shift(a: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    """a shifted so that out[y, x] = a[y + dy, x + dx] (fill outside)."""
    out = np.full_like(a, fill)
    H, W = a.shape
    ys, ye = max(0, -dy), min(H, H - dy)
    xs, xe = max(0, -dx), min(W, W - dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = a[ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def ridge_response(Hs: np.ndarray, res: float, side_m: float, n_dir: int = 8):
    """Directional crest response: how much a cell stands above BOTH sides, perpendicular to some
    direction. Side height = lowest value between FENCE_RIDGE_SIDE_MIN_M and side_m on that side (so a
    cot or pile against one side does not hide the wall as long as ground shows somewhere within reach).
    Returns (response in metres, best direction index, unit vectors (dy, dx) of the wall direction)."""
    t0 = max(1, int(round(C.FENCE_RIDGE_SIDE_MIN_M / res)))
    t1 = max(t0, int(round(side_m / res)))
    Hk = np.where(np.isnan(Hs), np.inf, Hs).astype(np.float32)   # empty cells are unknown, never "low"
    best = np.full(Hs.shape, -np.inf, np.float32)
    best_k = np.zeros(Hs.shape, np.int8)
    dirs = []
    for k in range(n_dir):
        th = np.pi * k / n_dir                      # wall direction
        ty, tx = np.sin(th), np.cos(th)
        ny, nx = tx, -ty                            # perpendicular (across the wall)
        dirs.append((ty, tx))
        lo_p = np.full(Hs.shape, np.inf, np.float32)
        lo_m = np.full(Hs.shape, np.inf, np.float32)
        for t in range(t0, t1 + 1):
            dy, dx = int(round(ny * t)), int(round(nx * t))
            lo_p = np.minimum(lo_p, _shift(Hk, dy, dx, np.inf))
            lo_m = np.minimum(lo_m, _shift(Hk, -dy, -dx, np.inf))
        r = np.nan_to_num(Hs, nan=-np.inf) - np.maximum(lo_p, lo_m)
        upd = r > best
        best[upd] = r[upd]
        best_k[upd] = k
    return best, best_k, np.array(dirs)


def detect_wall_ridge(ctx: PipelineContext) -> tuple[np.ndarray, np.ndarray]:
    """Walls/fences as crests of the non-building height raster, fitted into straight segments.

    1. Height raster from non-ground, non-building points (buildings removed, so a compound wall
       running into a house still stands above both of its own sides).
    2. Directional crest response (above both sides at ~0.6-1.2 m), thinned across the crest.
    3. Straight segments by probabilistic Hough on the crest cells.
    4. Collinear segments are joined over a gap when the gap is still raised (a cot, pile, smear
       hides the wall) or short; never across longer open ground (gates, driveways).
    Returns (candidate point mask (N,), wall-cell raster)."""
    grid = ctx.grid
    res = grid.res
    shape = grid.shape
    hag = ctx.hag
    cand = ((~ctx.is_ground) & (ctx.labels == 0)
            & (hag >= C.FENCE_CAND_MIN_HAG) & (hag <= C.FENCE_CAND_MAX_HAG))
    up = (~ctx.is_ground) & (ctx.labels != C.CLS_BUILDING) & (hag >= C.FENCE_CAND_MIN_HAG)
    Hs = np.zeros(grid.nx * grid.ny, np.float32)
    if up.any():
        np.maximum.at(Hs, ctx.cell[up], hag[up].astype(np.float32))
    occupied = np.bincount(ctx.cell, minlength=grid.nx * grid.ny) > 0
    Hs = np.where(occupied, Hs, np.nan).reshape(shape)            # cells without any point: unknown
    side_m = C.FENCE_RIDGE_SIDE_M[ctx.modality] if isinstance(C.FENCE_RIDGE_SIDE_M, dict) else C.FENCE_RIDGE_SIDE_M
    R, K, dirs = ridge_response(Hs, res, side_m)
    Hn = np.nan_to_num(Hs, nan=-1)
    crest = (R >= C.FENCE_RIDGE_MIN_M) & (Hn >= C.FENCE_SEED_MIN_HMAX) & (np.nan_to_num(Hs, nan=99) <= C.FENCE_RIDGE_MAX_HAG)
    weak_m = _per(C.FENCE_RIDGE_WEAK_M, ctx.modality)
    if weak_m is not None and crest.any():
        # hysteresis: a weaker crest counts when it continues a strong one (drone walls fade in and out
        # along their length; a lone weak crest is still ignored)
        weak = (R >= weak_m) & (Hn >= C.FENCE_RIDGE_WEAK_HMAX) & (np.nan_to_num(Hs, nan=99) <= C.FENCE_RIDGE_MAX_HAG)
        lab_w, _ = ndimage.label(weak | crest, structure=np.ones((3, 3), bool))
        keep_ids = np.unique(lab_w[crest])
        crest = np.isin(lab_w, keep_ids[keep_ids > 0])
    # thin across the crest: keep cells not lower in response than both neighbours across the wall
    keep = crest.copy()
    for k in range(len(dirs)):
        ty, tx = dirs[k]
        dy, dx = int(round(tx)), int(round(-ty))    # one cell across
        mk = crest & (K == k)
        if mk.any():
            a = _shift(np.where(crest, R, -np.inf), dy, dx, -np.inf)
            b = _shift(np.where(crest, R, -np.inf), -dy, -dx, -np.inf)
            keep[mk] &= (R[mk] >= a[mk]) & (R[mk] >= b[mk])
    crest = keep
    min_len = max(3, int(round(C.FENCE_LINE_MIN_M / res)))
    segs = probabilistic_hough_line(crest, threshold=max(3, min_len // 2), line_length=min_len,
                                    line_gap=max(1, int(round(_per(C.FENCE_LINE_GAP_M, ctx.modality) / res))),
                                    theta=np.linspace(-np.pi / 2, np.pi / 2, 180, endpoint=False), rng=0)
    # segments as (x0, y0, x1, y1) in cells; height = median crest height along the segment
    centre = np.zeros(shape, bool)
    bridge = np.zeros(shape, bool)
    S = []
    for (x0, y0), (x1, y1) in segs:
        rr, cc = draw_line(y0, x0, y1, x1)
        h = float(np.nanmedian(Hs[rr, cc])) if np.isfinite(Hs[rr, cc]).any() else 0.0
        centre[rr, cc] = True
        S.append((x0, y0, x1, y1, h))
    n_bridged = 0
    pairs = []
    if len(S) > 1:
        P = np.array(S, dtype=np.float64)
        ang = np.arctan2(P[:, 3] - P[:, 1], P[:, 2] - P[:, 0]) % np.pi
        ends = np.concatenate([P[:, 0:2], P[:, 2:4]])          # 2n endpoints (x, y)
        owner = np.concatenate([np.arange(len(S)), np.arange(len(S))])
        from scipy.spatial import cKDTree
        tree = cKDTree(ends)
        max_gap = C.FENCE_BRIDGE_MAX_M / res
        for i, j in tree.query_pairs(max_gap):
            a, b = owner[i], owner[j]
            if a == b:
                continue
            da = abs(ang[a] - ang[b]); da = min(da, np.pi - da)
            if np.degrees(da) > _per(C.FENCE_BRIDGE_MAX_ANGLE_DEG, ctx.modality):
                continue
            p, q = ends[i], ends[j]
            # lateral offset of q from line a
            ux, uy = np.cos(ang[a]), np.sin(ang[a])
            lat = abs((q[0] - P[a, 0]) * uy - (q[1] - P[a, 1]) * ux) * res
            if lat > _per(C.FENCE_BRIDGE_MAX_OFFSET_M, ctx.modality):
                continue
            gap = np.hypot(*(q - p)) * res
            rr, cc = draw_line(int(round(p[1])), int(round(p[0])), int(round(q[1])), int(round(q[0])))
            hmin = min(P[a, 4], P[b, 4])
            raised = np.nanmedian(np.nan_to_num(Hs[rr, cc], nan=0.0)) >= max(C.FENCE_SEED_MIN_HMAX, C.FENCE_BRIDGE_RAISED_FRAC * hmin)
            if gap <= C.FENCE_BRIDGE_OPEN_MAX_M or raised:
                bridge[rr, cc] = True
                n_bridged += 1
                pairs.append((int(a), int(b), float(p[0]), float(p[1]), float(q[0]), float(q[1])))
    centre_all = centre | bridge
    half = C.FENCE_MAX_HALF_WIDTH_M[ctx.modality]
    rad = max(1, int(np.ceil(half / res)))
    near = ndimage.binary_dilation(centre_all, structure=np.ones((3, 3), bool), iterations=rad)
    wall = near & (np.nan_to_num(Hs, nan=0.0) >= C.FENCE_CAND_MIN_HAG)
    dbg = np.zeros(shape, np.uint8)
    dbg[crest] = 2
    dbg[centre] = 1
    dbg[bridge & ~centre] = 3
    ctx.rasters["fence_debug"] = dbg
    ctx.reports["fence_debug_legend"] = {1: "wall line", 2: "crest, no line", 3: "bridged gap"}
    ctx.fence_ridge = {"segs": np.array(S, np.float64).reshape(-1, 5), "pairs": pairs, "Hs": Hs}
    ctx.reports["fence_seed_pass"] = {"crest_cells": int(crest.sum()), "lines": len(S), "bridges": n_bridged,
                                      "line_cells": int(centre.sum()), "bridge_cells": int((bridge & ~centre).sum())}
    return cand, wall


def detect_wall_skeleton(ctx: PipelineContext) -> tuple[np.ndarray, np.ndarray]:
    """Walls and fences as thin, straight centre lines of the raised top-view mask.

    For every raised cell the distance to the mask edge is its local half-width. The mask skeleton
    is cut at junctions; pieces whose half-width stays small, that are straight and long enough, are
    wall centre lines. A wall touching a bush, a car or a heap stays thin along its own stretch, so
    neighbours do not hide it (the old window test measured width over everything within 2.25 m).
    Returns (candidate point mask (N,), wall-cell raster).
    """
    grid = ctx.grid
    res = grid.res
    hag = ctx.hag
    shape = grid.shape
    cand = fence_candidates(ctx)
    ci = np.flatnonzero(cand)
    if ci.size < 30:
        return cand, np.zeros(shape, bool)
    cells = ctx.cell[ci]
    hmax = np.full(grid.nx * grid.ny, -np.inf)
    hmin = np.full(grid.nx * grid.ny, np.inf)
    np.maximum.at(hmax, cells, hag[ci])
    np.minimum.at(hmin, cells, hag[ci])
    hmax, hmin = hmax.reshape(shape), hmin.reshape(shape)
    raised = hmax >= C.FENCE_SEED_MIN_HMAX
    # close one-cell gaps (sparse lidar fences, drone holes), never across more than ~2 cells
    raised = ndimage.binary_closing(raised, structure=np.ones((3, 3), bool)) | raised
    band = C.FENCE_RIDGE_BAND_M[ctx.modality] if isinstance(C.FENCE_RIDGE_BAND_M, dict) else C.FENCE_RIDGE_BAND_M
    if band > 0:
        # judge thickness on the wall TOP: cells within the band below the highest point nearby.
        # Drone walls look 1-2 m wide from above (smeared skin, mangers, steps, piles along them),
        # but their top is a narrow ridge; heaps and bushes have rounded tops, cars broad flat ones.
        kt = 2 * max(1, int(round(C.FENCE_RIDGE_WIN_M / res))) + 1
        hm = np.where(raised & np.isfinite(hmax), hmax, -np.inf)
        local_top = ndimage.maximum_filter(hm, size=kt)
        mask = raised & (hm >= local_top - band)
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), bool)) & raised | mask
    else:
        mask = raised
    half_w = ndimage.distance_transform_edt(mask) * res             # metres to the nearest edge
    skel = skeletonize(mask)
    half = C.FENCE_MAX_HALF_WIDTH_M[ctx.modality]
    thin = skel & (half_w <= half)
    # cut at junctions so a wall is judged on its own straight run
    nb = ndimage.convolve(thin.astype(np.int16), np.ones((3, 3), np.int16), mode="constant") - thin
    pieces = thin & (nb <= 2)
    lab, n = ndimage.label(pieces, structure=np.ones((3, 3), int))
    if n == 0:
        return cand, np.zeros(shape, bool)
    idx = np.arange(1, n + 1)
    cnt = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.float64)
    Y, X = np.mgrid[0:shape[0], 0:shape[1]]
    sx = ndimage.sum(X, lab, idx); sy = ndimage.sum(Y, lab, idx)
    sxx = ndimage.sum(X * X, lab, idx); syy = ndimage.sum(Y * Y, lab, idx); sxy = ndimage.sum(X * Y, lab, idx)
    c = np.maximum(cnt, 1)
    vxx = sxx / c - (sx / c) ** 2; vyy = syy / c - (sy / c) ** 2; vxy = sxy / c - (sx / c) * (sy / c)
    tr = vxx + vyy
    disc = np.sqrt(np.maximum((vxx - vyy) ** 2 + 4 * vxy * vxy, 0))
    l1 = 0.5 * (tr + disc); l2 = np.maximum(0.5 * (tr - disc), 0)
    lin = l1 / (l1 + l2 + 1e-12)
    length = np.sqrt(12.0 * l1) * res + res
    # top height along the piece must be fairly even and the piece must stand on the ground
    top_std = np.sqrt(np.maximum(ndimage.variance(np.where(np.isfinite(hmax), hmax, 0), lab, idx), 0))
    # "stands on the ground": the lowest raised point within ~0.6 m to either side (a drone wall's
    # centre line holds only its top; the face points reaching down land in the neighbouring cells)
    kb = 2 * max(1, int(round(C.FENCE_BASE_SEARCH_M / res))) + 1
    hmin_near = ndimage.minimum_filter(np.where(np.isfinite(hmin), hmin, np.inf), size=kb)
    base = ndimage.minimum(hmin_near, lab, idx)
    keep = ((length >= C.FENCE_PIECE_MIN_M) & ((lin >= C.FENCE_MIN_LINEARITY) | (length < 2 * C.FENCE_PIECE_MIN_M))
            & (top_std <= C.FENCE_MAX_TOP_STD_M) & (base <= C.FENCE_MAX_BASE_HAG))
    lut = np.zeros(n + 1, bool)
    lut[1:] = keep
    centre = lut[lab]
    # hysteresis: centre-line cells that are only somewhat too thick, short pieces and junction cells
    # join a wall when they connect to an anchor piece (a step or pile against a wall must not
    # break it). Pieces with an uneven top or no ground below never join.
    if C.FENCE_GROW_HALF_WIDTH_M > 0:
        bad = np.zeros(n + 1, bool)
        bad[1:] = (top_std > C.FENCE_MAX_TOP_STD_M) | (base > C.FENCE_MAX_BASE_HAG)
        weak = skel & (half_w <= C.FENCE_GROW_HALF_WIDTH_M) & ~centre & ~bad[lab]
        chain, nc = ndimage.label(centre | weak, structure=np.ones((3, 3), int))
        if nc:
            anchored = np.zeros(nc + 1, bool)
            anchored[np.unique(chain[centre])] = True
            anchored[0] = False
            grown = anchored[chain] & ~centre
            ctx.reports["fence_grown_cells"] = int(grown.sum())
            centre = centre | grown
    # debug raster: why each centre-line cell was dropped (first failing rule), 0 = no skeleton
    # 1 kept, 2 too thick, 3 too short, 4 not straight, 5 uneven top, 6 does not reach the ground
    why = np.zeros(n + 1, np.uint8)
    why[1:] = np.select([keep, length < C.FENCE_PIECE_MIN_M,
                         ~((lin >= C.FENCE_MIN_LINEARITY) | (length < 2 * C.FENCE_PIECE_MIN_M)),
                         top_std > C.FENCE_MAX_TOP_STD_M, base > C.FENCE_MAX_BASE_HAG], [1, 3, 4, 5, 6], 1)
    dbg = np.where(skel, 2, 0).astype(np.uint8)
    dbg[pieces] = why[lab[pieces]]
    dbg[centre] = 1
    ctx.rasters["fence_debug"] = dbg
    ctx.reports["fence_seed_pass"] = {
        "skeleton_cells": int(skel.sum()), "thin_share": round(float(thin.sum() / max(skel.sum(), 1)), 3),
        "pieces": int(n), "pieces_kept": int(keep.sum()),
        "long_enough": round(float(np.mean(length >= C.FENCE_PIECE_MIN_M)), 3),
        "straight": round(float(np.mean(lin >= C.FENCE_MIN_LINEARITY)), 3),
        "even_top": round(float(np.mean(top_std <= C.FENCE_MAX_TOP_STD_M)), 3),
        "reaches_ground": round(float(np.mean(base <= C.FENCE_MAX_BASE_HAG)), 3)}
    # wall cells = raised cells within the local half-width of a kept centre line
    rad = int(np.ceil(half / res)) + 1
    near = ndimage.binary_dilation(centre, structure=np.ones((3, 3), bool), iterations=rad)
    skirt = C.FENCE_SKIRT_M if band > 0 else res
    wall = near & raised & (ndimage.distance_transform_edt(raised) * res <= half + skirt)
    return cand, wall


def detect_wall_ribbons(ctx: PipelineContext) -> tuple[np.ndarray, np.ndarray]:
    """Return (candidate point mask (N,), seed-cell raster) of thin, straight, ground-anchored ribbons."""
    grid = ctx.grid
    res = grid.res
    hag = ctx.hag
    cand = fence_candidates(ctx)
    shield_n = ctx.reports["fence_candidates"]["near_roof_removed"]
    ci = np.flatnonzero(cand)
    shape = grid.shape
    if ci.size < 30:
        return cand, np.zeros(shape, bool)

    cells = ctx.cell[ci]
    occ = np.bincount(cells, minlength=grid.nx * grid.ny).reshape(shape) > 0
    hmax = np.full(grid.nx * grid.ny, -np.inf)
    hmin = np.full(grid.nx * grid.ny, np.inf)
    np.maximum.at(hmax, cells, hag[ci])
    np.minimum.at(hmin, cells, hag[ci])
    hmax, hmin = hmax.reshape(shape), hmin.reshape(shape)
    nz = ctx.feats["nz"]
    nzs = np.bincount(cells, weights=np.nan_to_num(nz[ci], nan=0.0), minlength=grid.nx * grid.ny).reshape(shape)
    ncnt = np.bincount(cells, minlength=grid.nx * grid.ny).reshape(shape)
    nz_cell = np.where(ncnt > 0, nzs / np.maximum(ncnt, 1), 0.0)

    r = max(1, int(round(C.FENCE_WINDOW_M / res)))
    k = _disk(r)
    o = occ.astype(np.float64)
    Y, X = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    X *= res
    Y *= res
    n = _conv(o, k)
    nn = np.maximum(n, 1e-9)
    mx, my = _conv(o * X, k) / nn, _conv(o * Y, k) / nn
    vxx = _conv(o * X * X, k) / nn - mx * mx
    vyy = _conv(o * Y * Y, k) / nn - my * my
    vxy = _conv(o * X * Y, k) / nn - mx * my
    tr = vxx + vyy
    disc = np.sqrt(np.maximum((vxx - vyy) ** 2 + 4.0 * vxy * vxy, 0.0))
    l1 = np.maximum(0.5 * (tr + disc), 0.0)
    l2 = np.maximum(0.5 * (tr - disc), 0.0)
    lin = l1 / (l1 + l2 + 1e-12)
    along = np.sqrt(12.0 * l1)
    width = np.sqrt(12.0 * l2) + res            # occupied-cell spread + one cell of thickness
    hm = np.where(occ, hmax, 0.0)
    h_mean = _conv(hm, k) / nn
    h_std = np.sqrt(np.maximum(_conv(hm * hm, k) / nn - h_mean * h_mean, 0.0))
    base = ndimage.minimum_filter(np.where(occ, hmin, np.inf), footprint=k.astype(bool))
    nz_mean = _conv(np.where(occ, nz_cell, 0.0), k) / nn

    half = C.FENCE_MAX_HALF_WIDTH_M[ctx.modality]
    seed = (occ & (n >= C.FENCE_SEED_MIN_CELLS - 0.5) & (hmax >= C.FENCE_SEED_MIN_HMAX)
            & (base <= C.FENCE_MAX_BASE_HAG) & (h_std <= C.FENCE_MAX_TOP_STD_M)
            & (lin >= C.FENCE_MIN_LINEARITY) & (along >= C.FENCE_SEED_MIN_ALONG_M)
            & (width <= 2.0 * half)
            & ~((nz_mean >= C.FENCE_CAR_MIN_NZ) & (width >= C.FENCE_CAR_MIN_WIDTH_M)))
    conds = {"enough_cells": n >= C.FENCE_SEED_MIN_CELLS - 0.5, "tall_enough": hmax >= C.FENCE_SEED_MIN_HMAX,
             "reaches_ground": base <= C.FENCE_MAX_BASE_HAG, "even_top": h_std <= C.FENCE_MAX_TOP_STD_M,
             "straight": lin >= C.FENCE_MIN_LINEARITY, "long_enough": along >= C.FENCE_SEED_MIN_ALONG_M,
             "thin": width <= 2.0 * half}
    tall = occ & (hmax >= C.FENCE_SEED_MIN_HMAX)
    if tall.any():
        ctx.reports["fence_seed_pass"] = {k: round(float(np.mean(v[tall])), 3) for k, v in conds.items()}
        ctx.reports["fence_seed_pass"].update(width_median_m=round(float(np.median(width[tall])), 2),
                                              straight_median=round(float(np.median(lin[tall])), 2),
                                              cells_tall=int(tall.sum()), shielded_points=int(shield_n))
    rescue = max(1, int(round(C.FENCE_CORNER_RESCUE_M / res)))
    ribbon = ndimage.binary_dilation(seed, iterations=rescue) & occ
    return cand, ribbon


def absorb_wall_fringe(ctx: PipelineContext) -> int:
    """Undecided raised points just beside a fence/wall, no higher than its top and not green, join it.
    Walls are labelled within a band around their centre line; the most smeared skin, rubble at the
    foot and plaster lips just outside the band would otherwise end up class 1 beside the wall."""
    dist = C.FENCE_ABSORB_M[ctx.modality] if isinstance(C.FENCE_ABSORB_M, dict) else C.FENCE_ABSORB_M
    if dist <= 0:
        return 0
    grid = ctx.grid
    res = grid.res
    fence = ctx.labels == C.CLS_FENCE
    if not fence.any():
        return 0
    H, W = grid.shape
    top = np.full(H * W, -np.inf)
    np.maximum.at(top, ctx.cell[fence], ctx.hag[fence])
    top = top.reshape(H, W)
    k = max(1, int(round(dist / res)))
    near_top = ndimage.maximum_filter(top, size=2 * k + 1)
    f = ctx.feats
    green = np.zeros(ctx.n, bool)
    if "exg" in f:
        green = np.nan_to_num(f["exg"], nan=-1.0) >= C.FENCE_SHIELD_EXG
    vt = f.get("veg_total")
    if vt is not None:
        green |= np.nan_to_num(vt, nan=-9.0) >= C.FENCE_SHIELD_PLANT     # clearly plant-like: a bush beside the wall
    cand = ((ctx.labels == 0) & (~ctx.is_ground) & (ctx.hag >= C.FENCE_POINT_MIN_HAG) & ~green
            & (ctx.hag <= near_top.ravel()[ctx.cell] + C.FENCE_ABSORB_ABOVE_M))
    ctx.labels[cand] = C.CLS_FENCE
    ctx.reports["fence_absorbed_points"] = int(cand.sum())
    return int(cand.sum())


def building_edge_reference(ctx: PipelineContext) -> dict | None:
    """How noisy a wall top looks in THIS file, measured on confirmed buildings (class 6): in every
    roof-edge cell, the spread between the 50th and 90th height percentile of its building points;
    median over edge cells. Crisp lidar ~0.02-0.04 m, drone mud roofs ~0.2 m. Measured on points (not
    the raster outline, whose staircase on slanted edges adds fake noise). None with too few edges."""
    bf = ctx.rasters.get("bldg_final")
    if bf is None or (bf > 0).sum() < 50:
        return None
    bf = bf > 0
    edge = (bf & ~ndimage.binary_erosion(bf)).ravel()
    m = ctx.labels == C.CLS_BUILDING
    cell = ctx.cell[m]
    sel = edge[cell]
    if sel.sum() < C.FENCE_REF_MIN_EDGE_CELLS * 3:
        return None
    df_ = pd.DataFrame({"c": cell[sel], "z": ctx.hag[m][sel]})
    g = df_.groupby("c")["z"]
    cnt = g.size()
    spread = (g.quantile(0.9) - g.quantile(0.5))[cnt >= 3]
    if len(spread) < C.FENCE_REF_MIN_EDGE_CELLS:
        return None
    e = float(spread.median())
    out = {"edge_noise_m": round(e, 3), "edge_cells": int(len(spread))}
    if e > C.FENCE_REF_MAX_M:
        # roof edges this ragged are not crisp buildings (equipment, tree-covered or mis-labelled
        # objects); no wall could be judged against them, so keep the default tolerances
        ctx.reports["fence_building_reference"] = {**out, "used": False}
        return None
    ctx.reports["fence_building_reference"] = out
    return out


def spt_agreement(ctx: PipelineContext) -> float:
    """How far SPT can be trusted in this file: IoU of SPT's buildings with our confirmed buildings
    (raised points), mapped to a 0..1 weight factor. Out-of-domain files (SPT trained on DALES lidar)
    get little or no SPT weight automatically."""
    pb = ctx.probs.get("dales_building")
    if pb is None:
        return 0.0
    m = (~ctx.is_ground) & (ctx.hag >= 1.0)
    a = np.nan_to_num(pb[m], nan=0.0) > 0.5
    b = ctx.labels[m] == C.CLS_BUILDING
    inter, union = int((a & b).sum()), int((a | b).sum())
    iou = inter / union if union else 0.0
    w = float(np.clip((iou - C.SPT_TRUST_IOU_LO) / (C.SPT_TRUST_IOU_HI - C.SPT_TRUST_IOU_LO), 0.0, 1.0))
    ctx.reports["spt_agreement"] = {"building_iou": round(iou, 3), "weight_factor": round(w, 2)}
    return w


def _ramp(x, lo, hi, vlo, vhi):
    t = np.clip((np.asarray(x, np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return vlo + t * (vhi - vlo)


def decide_ridge_walls(ctx: PipelineContext) -> pd.DataFrame:
    """Step 2: judge every straight crest segment by its cross-section and assign points from it.

    Points near a segment are expressed in wall coordinates: s along it, u across it, height. From the
    top band (HAG >= 60 % of the crest height): thinness sigma_u (wall/fence narrow, hedge or shrub
    line wide), crest flatness along s, straightness of the crest line, coverage of the top along s.
    Votes start at 0 (a segment must earn class 20). Segments joined by bridges are decided together
    (length-weighted). Accepted walls take the points inside their cross-section slab; a segment along
    a roof edge is a building wall (6)."""
    from scipy.spatial import cKDTree
    R = getattr(ctx, "fence_ridge", None)
    grid = ctx.grid
    res = grid.res
    mod = ctx.modality
    if R is None or len(R["segs"]) == 0:
        ctx.reports["fence_decisions"] = {}
        ctx.reports["n_fence_points"] = 0
        return pd.DataFrame()
    S = R["segs"]
    n = len(S)
    pool = np.flatnonzero((~ctx.is_ground) & (ctx.labels == 0) & (ctx.hag >= C.FENCE_POINT_MIN_HAG)
                          & (ctx.hag <= C.FENCE_RIDGE_MAX_HAG + 0.5))
    if pool.size == 0:
        ctx.reports["fence_decisions"] = {}
        ctx.reports["n_fence_points"] = 0
        return pd.DataFrame()
    px = ctx.xyz[pool, 0] - grid.x0
    py = ctx.xyz[pool, 1] - grid.y0
    tree = cKDTree(np.column_stack([px, py]))
    hp = ctx.hag[pool]
    f = ctx.feats
    vt = np.nan_to_num(f.get("veg_total", np.zeros(ctx.n))[pool], nan=0.0)
    if C.FENCE_PLANT_BY_GREEN[mod]:
        # drone wall skins score plant-like (smooth-skin geometry, texture); greenness is the reliable cue there
        from sptin_v4.vegetation.veg_engine import is_green
        vt = np.where(is_green(ctx, by_colour_only=True)[pool], 9.0, 0.0)
    gr = f.get("exg_rel")
    gr = np.nan_to_num(gr[pool], nan=0.0) if gr is not None else np.zeros(pool.size)
    mr = f.get("multi_return")
    mr = np.nan_to_num(mr[pool], nan=0.0) if (mr is not None and mod == "airborne_lidar") else None
    pf = ctx.probs.get("dales_fence")
    pf = pf[pool] if pf is not None else None
    bf = ctx.rasters.get("bldg_final", np.zeros(grid.shape, np.uint8)) > 0
    ndsm = ctx.rasters["ndsm"]
    smear = C.FENCE_SLAB_SMEAR_M[mod]
    U = C.FENCE_XSEC_HALF_M
    # raised blocks wider than any wall (sheds, stores, stacks beside a wall): never wall points
    blk = np.zeros(pool.size, bool)
    bw = _per(C.FENCE_BLOCK_MIN_M, mod) if C.FENCE_BLOCK_MIN_M else None
    if bw:
        rb = max(1, int(np.ceil((bw / res - 1) / 2)))
        yy, xx = np.mgrid[-rb:rb + 1, -rb:rb + 1]
        raised = np.nan_to_num(R["Hs"], nan=0.0) >= C.FENCE_SEED_MIN_HMAX
        block = ndimage.binary_opening(raised, structure=(xx ** 2 + yy ** 2) <= rb * rb + 0.5)
        blk = block.ravel()[ctx.cell[pool]]
        ctx.reports["fence_block_cells"] = int(block.sum())
    rows = []
    members = []
    for i in range(n):
        x0, y0, x1, y1, h = S[i]
        a = np.array([(x0 + 0.5) * res, (y0 + 0.5) * res]); b = np.array([(x1 + 0.5) * res, (y1 + 0.5) * res])
        L = float(np.hypot(*(b - a)))
        t = (b - a) / max(L, 1e-6)
        nrm = np.array([-t[1], t[0]])
        mid = (a + b) / 2
        idx = np.array(tree.query_ball_point(mid, L / 2 + U + res), dtype=np.int64)
        feats = dict(length_m=L, height_m=h, n_pts=0, width=np.nan, sigma_u=np.nan, flat=np.nan, straight=np.nan,
                     cover=np.nan, green=np.nan, plant=np.nan, porous=np.nan, spt=np.nan, bside=0.0)
        if idx.size:
            d = np.column_stack([px[idx], py[idx]]) - a
            sv = d @ t; uv = d @ nrm
            ok = (sv >= -res) & (sv <= L + res) & (np.abs(uv) <= U)
            idx, sv, uv = idx[ok], sv[ok], uv[ok]
        top = hp[idx] >= C.FENCE_XSEC_TOP_FRAC * h if idx.size else np.zeros(0, bool)
        if top.any():
            # the wall's own line: top points near the crest line; neighbours beyond the window are ignored
            near0 = top & (np.abs(uv) <= C.FENCE_XSEC_WIDTH_WIN_M)
            off0 = float(np.median(uv[near0])) if near0.any() else 0.0
            top = top & (np.abs(uv - off0) <= C.FENCE_XSEC_WIDTH_WIN_M)
        if top.sum() >= C.FENCE_XSEC_MIN_PTS:
            ut = uv[top]; st = sv[top]; ht = hp[idx][top]
            off = float(np.median(ut))
            sig = 1.4826 * float(np.median(np.abs(ut - off)))
            nb = max(2, int(np.ceil(L / C.FENCE_XSEC_BIN_M)))
            bi = np.clip((st / max(L, 1e-6) * nb).astype(int), 0, nb - 1)
            cnt = np.bincount(bi, minlength=nb)
            cover = float(np.mean(cnt >= 2))
            crest = np.full(nb, np.nan); cu = np.full(nb, np.nan); wk = np.full(nb, np.nan)
            for k in np.flatnonzero(cnt >= 2):
                mk = bi == k
                crest[k] = np.percentile(ht[mk], 90); cu[k] = np.median(ut[mk])
                # width near the crest in this slice: points >= 85 % of its top, within the width window
                tk = mk & (ht >= C.FENCE_XSEC_CREST_FRAC * crest[k]) & (np.abs(ut - cu[k]) <= C.FENCE_XSEC_WIDTH_WIN_M)
                if tk.sum() >= 3:
                    wk[k] = float(np.percentile(ut[tk], 90) - np.percentile(ut[tk], 10))
            okb = np.isfinite(crest)
            flat = straight = np.nan
            if okb.sum() >= 3:
                xs = (np.flatnonzero(okb) + 0.5) * L / nb
                # typical jump between neighbouring slices: a stepped wall jumps once, a bush top everywhere
                flat = float(np.median(np.abs(np.diff(crest[okb]))))
                straight = float(np.sqrt(np.mean((cu[okb] - off) ** 2)))
            j = idx[top]
            feats.update(width=float(np.nanmedian(wk)) if np.isfinite(wk).any() else np.nan)
            feats.update(n_pts=int(top.sum()), sigma_u=sig, flat=flat, straight=straight, cover=cover,
                         green=float(np.median(gr[j])), plant=float(np.median(vt[j])),
                         porous=float(np.mean(mr[j])) if mr is not None else np.nan,
                         spt=float(np.median(pf[j])) if pf is not None else np.nan, off=off)
        # building on a side (+/- 0.6 m, sampled along the segment)
        ss = np.linspace(0, L, max(3, int(L / res)))
        side = []
        roof_h = []
        for sgn in (1, -1):
            q = a[None, :] + ss[:, None] * t[None, :] + sgn * C.FENCE_BSIDE_M * nrm[None, :]
            ci = np.clip((q[:, 0] / res).astype(int), 0, grid.nx - 1); ri = np.clip((q[:, 1] / res).astype(int), 0, grid.ny - 1)
            on_b = bf[ri, ci]
            side.append(float(on_b.mean()))
            roof_h.append(float(np.median(ndsm[ri, ci][on_b])) if on_b.any() else np.nan)
        k_b = int(np.argmax(side))
        feats["bside"] = side[k_b]
        feats["roof_h"] = roof_h[k_b]
        rows.append(feats)
        members.append((idx, sv, uv))
    df = pd.DataFrame(rows)
    sig = df["sigma_u"].to_numpy(); wid = df["width"].to_numpy(); flat = df["flat"].to_numpy(); st = df["straight"].to_numpy()
    cov = df["cover"].to_numpy(); h = df["height_m"].to_numpy(); L = df["length_m"].to_numpy()
    # tolerances from this file's own building edges (never below the crisp-lidar floor)
    flat_r = list(C.FENCE_V_FLAT_FLOOR); str_r = list(C.FENCE_V_STRAIGHT_FLOOR); thin_r = list(C.FENCE_V_THIN[mod])
    ref = building_edge_reference(ctx)
    if ref is not None:
        e = C.FENCE_REF_FACTOR * ref["edge_noise_m"]
        for r in (flat_r, str_r):
            if e > r[0]:
                span = r[1] - r[0]
                grow = (e / r[0]) ** 0.5          # the soft band widens with the noise, more gently
                r[0], r[1] = e, e + span * grow
    ctx.reports["fence_calibration"] = {"reference": ref, "flat": [round(x, 3) for x in flat_r[:2]],
                                        "straight": [round(x, 3) for x in str_r[:2]], "thin": [round(x, 3) for x in thin_r[:2]]}
    votes = {
        "thin": np.where(np.isfinite(wid), _ramp(wid, *thin_r), -1.0),
        # crest regularity: a noisy crest jitters in height and sideways together -> one capped vote
        "regular": np.clip(np.where(np.isfinite(flat), _ramp(flat, *flat_r), 0.0)
                           + np.where(np.isfinite(st), _ramp(st, *str_r), 0.0), *C.FENCE_REGULAR_CAP),
        "covered": np.where(np.isfinite(cov), _ramp(cov, *C.FENCE_V_COVER), -1.0),
        "plant": np.where(df["plant"].to_numpy() >= C.FENCE_V_PLANT_MIN, C.FENCE_V_PLANT_SCORE, 0.0),
        "hedge": np.where(((df["green"].to_numpy() >= C.HEDGE_MIN_EXG_REL)
                           | (np.nan_to_num(df["porous"].to_numpy(), nan=0.0) >= C.HEDGE_MIN_MULTI_RETURN))
                          & (np.nan_to_num(wid, nan=1.0) >= C.FENCE_HEDGE_MIN_WIDTH), C.HEDGE_VETO_SCORE, 0.0),
    }
    spt = df["spt"].to_numpy()
    if np.isfinite(spt).any():
        w = C.FENCE_SPT_WEIGHT[mod] * spt_agreement(ctx)
        votes["spt"] = np.where(np.isfinite(spt), w * np.clip(logit(np.clip(spt, 1e-3, 1 - 1e-3)), *C.FENCE_SPT_CLIP), 0.0)
    total = np.sum(list(votes.values()), axis=0) + C.FENCE_START_SCORE
    # groups joined by bridges: length-weighted decision
    parent = np.arange(n)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a_, b_, *_ in R["pairs"]:
        ra, rb = find(a_), find(b_)
        if ra != rb:
            parent[ra] = rb
    # corners and T-junctions: an end of one segment within FENCE_JOIN_M of another segment joins them
    E = np.column_stack([(S[:, 0] + 0.5) * res, (S[:, 1] + 0.5) * res, (S[:, 2] + 0.5) * res, (S[:, 3] + 0.5) * res])
    if n > 1:
        ends = np.concatenate([E[:, 0:2], E[:, 2:4]])
        own = np.concatenate([np.arange(n), np.arange(n)])
        mids = (E[:, 0:2] + E[:, 2:4]) / 2
        half = np.hypot(E[:, 2] - E[:, 0], E[:, 3] - E[:, 1]) / 2
        mt = cKDTree(mids)
        for e_i, pnt in enumerate(ends):
            a_ = own[e_i]
            for b_ in mt.query_ball_point(pnt, float(half.max()) + C.FENCE_JOIN_M):
                if b_ == a_:
                    continue
                p0, p1 = E[b_, 0:2], E[b_, 2:4]
                v = p1 - p0
                tt = np.clip(np.dot(pnt - p0, v) / max(np.dot(v, v), 1e-9), 0, 1)
                if np.hypot(*(p0 + tt * v - pnt)) <= C.FENCE_JOIN_M:
                    ra, rb = find(a_), find(b_)
                    if ra != rb:
                        parent[ra] = rb
    grp = np.array([find(i) for i in range(n)])
    g_len = pd.Series(L).groupby(grp).transform("sum").to_numpy()
    g_score = (pd.Series(total * L).groupby(grp).transform("sum") / pd.Series(L).groupby(grp).transform("sum")).to_numpy()
    # length: 2.0 m in general, 1.2 m when tied to a building or to other wall pieces (corner / T / bridge),
    # 4.0 m for isolated low walls (< 1 m)
    tied = (df["bside"].to_numpy() > 0) | (pd.Series(np.ones(n)).groupby(grp).transform("sum").to_numpy() > 1)
    min_len = np.where(tied, C.FENCE_LEN_TIED_M, C.FENCE_LEN_M)
    min_len = np.where(~tied & (h < C.FENCE_LOW_WALL_M), C.FENCE_LOW_WALL_MIN_LEN_M, min_len)
    # along a roof edge AND reaching about roof height = the building's own wall/parapet (6);
    # a compound wall built against a house is lower than its roof and stays a wall (20)
    rh = df["roof_h"].to_numpy() if "roof_h" in df.columns else np.full(n, np.nan)
    bwall = (df["bside"].to_numpy() >= C.FENCE_PARAPET_ROOF_FRAC) & (h >= np.nan_to_num(rh, nan=0.0) - C.FENCE_BELOW_ROOF_M)
    too_small = (g_len < min_len) | (h < C.FENCE_MIN_HEIGHT_M)
    is_fence = ~too_small & ~bwall & (g_score > 0)
    decision = np.where(bwall, "building_wall", np.where(too_small, "too_small",
                        np.where(is_fence, "fence", np.where(votes["hedge"] < 0, "hedge_veto", "rejected"))))
    # continuity: accepted fence pieces in line are joined over a longer gap when the gap still holds
    # points on the line (a sparse chain-link mesh); a gate or driveway gap is empty
    pairs = list(R["pairs"])
    n_cont = 0
    fidx = np.flatnonzero(is_fence)
    if fidx.size > 1:
        Ef = E[fidx]
        ends = np.concatenate([Ef[:, 0:2], Ef[:, 2:4]])
        own = np.concatenate([fidx, fidx])
        etree = cKDTree(ends)
        angs = np.arctan2(E[:, 3] - E[:, 1], E[:, 2] - E[:, 0]) % np.pi
        done = set()
        why_c = {"pairs": 0, "same_piece": 0, "angle": 0, "offset": 0, "no_points": 0, "empty_gap": 0}
        for i_, j_ in etree.query_pairs(C.FENCE_CONT_MAX_M):
            a_, b_ = int(own[i_]), int(own[j_])
            if a_ == b_ or (a_, b_) in done:
                why_c["same_piece"] += 1
                continue
            why_c["pairs"] += 1
            da = abs(angs[a_] - angs[b_]); da = min(da, np.pi - da)
            if np.degrees(da) > _per(C.FENCE_CONT_MAX_ANGLE_DEG, mod):
                why_c["angle"] += 1
                continue
            p0, q0 = ends[i_], ends[j_]
            gl = float(np.hypot(*(q0 - p0)))
            if gl < res:
                continue
            tdir = np.array([np.cos(angs[a_]), np.sin(angs[a_])])
            dq = q0 - p0
            lat = abs(tdir[0] * dq[1] - tdir[1] * dq[0])
            if lat > _per(C.FENCE_CONT_MAX_OFFSET_M, mod):
                why_c["offset"] += 1
                continue
            tb = (q0 - p0) / gl; nb_ = np.array([-tb[1], tb[0]])
            ii = np.array(tree.query_ball_point((p0 + q0) / 2, gl / 2 + C.FENCE_CONT_LINE_M), dtype=np.int64)
            if ii.size == 0:
                why_c["no_points"] += 1
                continue
            d = np.column_stack([px[ii], py[ii]]) - p0
            sv_, uv_ = d @ tb, d @ nb_
            on = (sv_ >= 0) & (sv_ <= gl) & (np.abs(uv_) <= C.FENCE_CONT_LINE_M) & (hp[ii] >= C.FENCE_MIN_HEIGHT_M)
            nbins = max(1, int(np.ceil(gl / C.FENCE_XSEC_BIN_M)))
            hit = np.zeros(nbins, bool)
            hit[np.clip((sv_[on] / gl * nbins).astype(int), 0, nbins - 1)] = True
            if hit.mean() < C.FENCE_CONT_MIN_SHARE:
                why_c["empty_gap"] += 1
            if hit.mean() >= C.FENCE_CONT_MIN_SHARE:
                done.add((a_, b_))
                pairs.append((a_, b_, p0[0] / res - 0.5, p0[1] / res - 0.5, q0[0] / res - 0.5, q0[1] / res - 0.5))
                parent[find(a_)] = find(b_)
                n_cont += 1
    ctx.reports["fence_continuity_joins"] = {"joins": n_cont, **(why_c if fidx.size > 1 else {})}
    # point assignment from the cross-section slab
    lab = np.zeros(pool.size, np.uint8)
    for i in range(n):
        if decision[i] not in ("fence", "building_wall"):
            continue
        idx, sv, uv = members[i]
        if idx.size == 0:
            continue
        off = df.at[i, "off"] if "off" in df.columns and np.isfinite(df.at[i, "off"]) else 0.0
        core = max(C.FENCE_SLAB_MIN_HALF_M, 0.5 * np.nan_to_num(wid[i], nan=0.4))
        du = np.abs(uv - off)
        inside = (du <= core + smear) & (hp[idx] <= h[i] + C.FENCE_SLAB_ABOVE_M)
        inside &= ~((du > core) & (vt[idx] >= C.FENCE_V_PLANT_MIN))      # a bush beside the wall stays a bush
        inside &= ~blk[idx]
        lab[idx[inside]] = C.CLS_FENCE if decision[i] == "fence" else C.CLS_BUILDING
    # bridges inherit their group's decision
    for a_, b_, pxa, pya, qxa, qya in pairs:
        if not (is_fence[a_] or is_fence[b_]):
            continue
        p0 = np.array([(pxa + 0.5) * res, (pya + 0.5) * res]); q0 = np.array([(qxa + 0.5) * res, (qya + 0.5) * res])
        Lb = float(np.hypot(*(q0 - p0)))
        if Lb < res:
            continue
        tb = (q0 - p0) / Lb; nb_ = np.array([-tb[1], tb[0]])
        idx = np.array(tree.query_ball_point((p0 + q0) / 2, Lb / 2 + C.FENCE_SLAB_MIN_HALF_M + smear), dtype=np.int64)
        if idx.size == 0:
            continue
        d = np.column_stack([px[idx], py[idx]]) - p0
        sv, uv = d @ tb, d @ nb_
        hmax = max(h[a_], h[b_])
        inside = ((sv >= 0) & (sv <= Lb) & (np.abs(uv) <= C.FENCE_SLAB_MIN_HALF_M + smear)
                  & (hp[idx] <= hmax + C.FENCE_SLAB_ABOVE_M) & (vt[idx] < C.FENCE_V_PLANT_MIN) & ~blk[idx])
        lab[idx[inside] ] = np.where(lab[idx[inside]] == 0, C.CLS_FENCE, lab[idx[inside]])
    # wall zone for accepted walls (drone walls are wide smeared skins): every raised point within the
    # wall's half-width + smear of its accepted lines and joins, no higher than the local top, not plant-like
    acc = np.zeros(grid.shape, bool)
    for i in np.flatnonzero(is_fence):
        x0, y0, x1, y1, _ = S[i]
        rr, cc = draw_line(int(y0), int(x0), int(y1), int(x1))
        acc[rr, cc] = True
    for a_, b_, pxa, pya, qxa, qya in pairs:
        if is_fence[a_] or is_fence[b_]:
            rr, cc = draw_line(int(round(pya)), int(round(pxa)), int(round(qya)), int(round(qxa)))
            ok_ = (rr >= 0) & (rr < grid.ny) & (cc >= 0) & (cc < grid.nx)
            acc[rr[ok_], cc[ok_]] = True
    if acc.any():
        half_z = C.FENCE_ZONE_HALF_M[mod]
        zone = ndimage.binary_dilation(acc, structure=np.ones((3, 3), bool), iterations=max(1, int(round(half_z / res))))
        Hz = np.nan_to_num(R["Hs"], nan=0.0)
        top_local = ndimage.maximum_filter(np.where(acc, Hz, 0.0), size=2 * max(1, int(round(half_z / res))) + 1)
        cpool = ctx.cell[pool]
        zf = zone.ravel()[cpool]
        add = zf & (lab == 0) & (hp <= top_local.ravel()[cpool] + C.FENCE_SLAB_ABOVE_M) & (vt < C.FENCE_V_PLANT_MIN) & ~blk
        lab[add] = C.CLS_FENCE
    sel = lab > 0
    ctx.labels[pool[sel]] = lab[sel]
    # debug raster: segment lines coloured by decision
    code = {"fence": 1, "rejected": 2, "too_small": 3, "building_wall": 4, "hedge_veto": 5}
    dbg = np.zeros(grid.shape, np.uint8)
    for i in range(n):
        x0, y0, x1, y1, _ = S[i]
        rr, cc = draw_line(int(y0), int(x0), int(y1), int(x1))
        dbg[rr, cc] = code.get(str(decision[i]), 2)
    for a_, b_, pxa, pya, qxa, qya in pairs:
        if is_fence[a_] or is_fence[b_]:
            rr, cc = draw_line(int(round(pya)), int(round(pxa)), int(round(qya)), int(round(qxa)))
            ok_ = (rr >= 0) & (rr < grid.ny) & (cc >= 0) & (cc < grid.nx)
            dbg[rr[ok_], cc[ok_]] = np.where(dbg[rr[ok_], cc[ok_]] == 0, 6, dbg[rr[ok_], cc[ok_]])
    ctx.rasters["fence_debug"] = dbg
    ctx.reports["fence_debug_legend"] = {1: "fence", 2: "rejected", 3: "too short", 4: "building wall", 5: "hedge", 6: "join"}
    for k, v in votes.items():
        df[f"w_{k}"] = v
    df["total"] = total; df["group_score"] = g_score; df["group_len_m"] = g_len; df["decision"] = decision
    df.index.name = "seg_id"
    df.to_csv(os.path.join(ctx.out_dir, "fence_segments.csv"))
    ctx.reports["fence_decisions"] = {k: int(v) for k, v in df["decision"].value_counts().items()}
    ctx.reports["n_fence_points"] = int((ctx.labels == C.CLS_FENCE).sum())
    logger.info("Fences (ridge): %s; %d fence points", ctx.reports["fence_decisions"], ctx.reports["n_fence_points"])
    return df


def run_fences(ctx: PipelineContext) -> pd.DataFrame:
    """Detect wall/fence segments, decide each, label class 20 (or 6 for building walls)."""
    grid = ctx.grid
    res = grid.res
    mod = ctx.modality
    if C.FENCE_DETECTOR == "shape":
        from sptin_v4.fence.fence_shape import run_fences_shape
        return run_fences_shape(ctx)
    if C.FENCE_DETECTOR == "ridge":
        detect_wall_ridge(ctx)
        return decide_ridge_walls(ctx)
    if C.FENCE_DETECTOR == "ridge_old_votes":
        cand, ribbon = detect_wall_ridge(ctx)
    elif C.FENCE_DETECTOR == "both":
        cand, rib_a = detect_wall_ribbons(ctx)
        pass_a = ctx.reports.get("fence_seed_pass")
        _, rib_b = detect_wall_skeleton(ctx)
        ctx.reports["fence_seed_pass"] = {"window": pass_a, "skeleton": ctx.reports.get("fence_seed_pass"),
                                          "cells_window": int(rib_a.sum()), "cells_skeleton": int(rib_b.sum()),
                                          "cells_both": int((rib_a & rib_b).sum())}
        ribbon = rib_a | rib_b
    elif C.FENCE_DETECTOR == "skeleton":
        cand, ribbon = detect_wall_skeleton(ctx)
    else:
        cand, ribbon = detect_wall_ribbons(ctx)
    segl, m = ndimage.label(ribbon, structure=np.ones((3, 3), int))
    if m == 0:
        ctx.reports["fence_decisions"] = {}
        ctx.reports["n_fence_points"] = 0
        return pd.DataFrame()
    idx = np.arange(1, m + 1)
    pt_seg = segl.ravel()[ctx.cell]
    pt_seg = np.where(cand, pt_seg, 0)

    skel = skeletonize(segl > 0)
    length = ndimage.sum(skel, segl, idx) * res
    area = np.bincount(segl.ravel(), minlength=m + 1)[1:] * res * res
    thick = area / np.maximum(length, res)
    height = ndimage.median(ctx.rasters["ndsm"], segl, idx)

    kk = max(1, int(round(C.FENCE_SIDE_OFFSET_M / res)))
    segmask = segl > 0
    side = ndimage.binary_dilation(segmask, iterations=kk) & ~ndimage.binary_dilation(segmask, iterations=1)
    _, (ri, cj) = ndimage.distance_transform_edt(~segmask, return_indices=True)
    side_ids = np.where(side, segl[ri, cj], 0)
    bf = ctx.rasters.get("bldg_final", np.zeros(grid.shape, np.uint8)).astype(np.float64)
    roof_frac = np.nan_to_num(ndimage.mean(bf, side_ids, idx), nan=0.0)

    def seg_mean(v: np.ndarray | None) -> np.ndarray:
        if v is None:
            return np.full(m, np.nan)
        ok = (pt_seg > 0) & np.isfinite(v)
        s = np.bincount(pt_seg[ok], weights=v[ok], minlength=m + 1)[1:]
        c = np.bincount(pt_seg[ok], minlength=m + 1)[1:]
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    def seg_median(v: np.ndarray | None) -> np.ndarray:
        if v is None:
            return np.full(m, np.nan)
        ok = (pt_seg > 0) & np.isfinite(v)
        if not ok.any():
            return np.full(m, np.nan)
        s_ = pd.Series(v[ok]).groupby(pt_seg[ok]).median()
        out = np.full(m, np.nan)
        out[s_.index.values - 1] = s_.values
        return out

    f = ctx.feats
    mr = seg_mean(f.get("multi_return")) if mod == "airborne_lidar" else np.full(m, np.nan)
    if "ndvi" in f:
        green_v, green_thr = seg_mean(f["ndvi"]), C.HEDGE_MIN_NDVI
    elif "exg_rel" in f:
        green_v, green_thr = seg_mean(f["exg_rel"]), C.HEDGE_MIN_EXG_REL
    else:
        green_v, green_thr = np.full(m, np.nan), np.inf
    dales_f = seg_mean(ctx.probs.get("dales_fence"))

    green = np.nan_to_num(green_v, nan=-np.inf) >= green_thr
    porous = np.nan_to_num(mr, nan=0.0) >= C.HEDGE_MIN_MULTI_RETURN
    hedge = (thick >= C.HEDGE_MIN_THICK_M) & (green | porous)
    mesh = (thick <= C.MESH_MAX_THICK_M) & ~green
    veto = np.where(hedge & ~mesh, C.HEDGE_VETO_SCORE, 0.0)
    shield_on = C.FENCE_FOLIAGE_SHIELD[mod] if isinstance(C.FENCE_FOLIAGE_SHIELD, dict) else C.FENCE_FOLIAGE_SHIELD
    if shield_on:
        exg_med = seg_median(f.get("exg"))
        veto = np.where(np.nan_to_num(exg_med, nan=-1.0) >= C.FENCE_SEG_MAX_EXG, C.HEDGE_VETO_SCORE, veto)
    scores = {
        "goat": np.full(m, C.FENCE_GOAT_SCORE, np.float32),
        "dales": np.clip(logit(dales_f), C.FENCE_DALES_MIN_SCORE, C.SCORE_CLIP) if np.isfinite(dales_f).any() else None,
        "veto": veto.astype(np.float32),
    }
    total, contrib = fuse(scores, weights_for(C.FENCE_WEIGHTS, mod), C.FENCE_PRIOR)
    # V3.3: shorter stubs are fine when they run into a building (compound walls)
    bt = ctx.rasters.get("bldg_final")
    if bt is not None and bt.any():
        near_b = ndimage.distance_transform_edt(bt == 0) * res <= C.FENCE_TOUCH_BLDG_M
        touches = ndimage.maximum(near_b.astype(np.uint8), segl, idx) > 0
    else:
        touches = np.zeros(m, bool)
    min_len = np.where(touches, C.FENCE_MIN_LENGTH_TOUCH_M, C.FENCE_MIN_LENGTH_M)
    too_small = (length < min_len) | (height < C.FENCE_MIN_HEIGHT_M)
    bwall = ~too_small & (roof_frac >= C.FENCE_PARAPET_ROOF_FRAC)
    is_fence = ~too_small & ~bwall & (total > 0)
    decision = np.where(too_small, "too_small", np.where(bwall, "building_wall",
                        np.where(is_fence, "fence", np.where(veto < 0, "hedge_veto", "rejected"))))

    lab_pts = (pt_seg > 0) & (ctx.hag >= C.FENCE_POINT_MIN_HAG) & (ctx.labels == 0)
    seg_ok = np.zeros(m + 1, bool)
    seg_ok[1:] = is_fence
    seg_bw = np.zeros(m + 1, bool)
    seg_bw[1:] = bwall
    ctx.labels[lab_pts & seg_ok[pt_seg]] = C.CLS_FENCE
    ctx.labels[lab_pts & seg_bw[pt_seg]] = C.CLS_BUILDING
    absorb_wall_fringe(ctx)

    X, Y = grid.cell_centers()
    df = pd.DataFrame({
        "cx": ndimage.mean(X, segl, idx), "cy": ndimage.mean(Y, segl, idx),
        "length_m": length, "area_m2": area, "thick_m": thick, "height_m": height,
        "roof_frac": roof_frac, "touches_bldg": touches, "mr_mean": mr, "green_mean": green_v, "dales_fence": dales_f,
        **{f"w_{k}": v for k, v in contrib.items()}, "total": total, "decision": decision,
    }, index=pd.Index(idx, name="seg_id"))
    df.to_csv(os.path.join(ctx.out_dir, "fence_segments.csv"))
    ctx.reports["fence_decisions"] = {k: int(v) for k, v in df["decision"].value_counts().items()}
    ctx.reports["n_fence_points"] = int((ctx.labels == C.CLS_FENCE).sum())
    logger.info("Fences: %s; %d fence points", ctx.reports["fence_decisions"], ctx.reports["n_fence_points"])
    return df
