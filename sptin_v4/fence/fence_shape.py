"""Fence engine "shape": walls are structures without a roof.

Every raised, non-plant structure is mapped from above (buildings included). Where the structure is
wide enough to carry a roof it is a building (or a block: shed, stack). Where it is only a thin, long
strip it has no roof: a wall or fence. No line fitting, no votes per segment.

  1. structure cells: cells whose top is >= FENCE_SHAPE_MIN_H above ground and that are not plant
     (plant = most raised points vote plant; with RGB on drone: green). Building cells always count.
  2. body = morphological opening with a disk as wide as FENCE_SHAPE_MAX_WIDTH_M: what survives can
     hold a roof. thin = structure minus body, minus building cells.
  3. thin pieces (connected) are walls when long (>= FENCE_SHAPE_MIN_LEN_M along their skeleton),
     narrow (area / length <= the width), not taller than a wall, and not just a strip hugging a
     building edge.
  4. undecided raised points in wall cells become class 20.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import skeletonize

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger(__name__)


def _per(v, mod):
    return v.get(mod) if isinstance(v, dict) else v


def _disk(diam_m: float, res: float) -> np.ndarray:
    r = max(1, int(np.ceil((diam_m / res - 1) / 2)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= r * r + 0.5


def run_fences_shape(ctx: PipelineContext) -> pd.DataFrame:
    g = ctx.grid
    res, (H, W) = g.res, g.shape
    mod = ctx.modality
    n_cells = H * W
    lab = ctx.labels
    hag = ctx.hag
    cell = ctx.cell
    min_h = C.FENCE_SHAPE_MIN_H
    max_h = C.FENCE_SHAPE_MAX_H
    wmax = _per(C.FENCE_SHAPE_MAX_WIDTH_M, mod)

    bf = ctx.rasters.get("bldg_final")
    bmask = (bf > 0) if bf is not None else np.zeros((H, W), bool)
    bmask = bmask | (np.bincount(cell[lab == C.CLS_BUILDING], minlength=n_cells).reshape(H, W) > 0)

    # --- 1. structure cells: every raised non-plant point, buildings included (building first)
    pool = (~ctx.is_ground) & np.isin(lab, (C.CLS_UNDECIDED, C.CLS_BUILDING)) & np.isfinite(hag)
    raised = pool & (hag >= min_h)
    vt = np.nan_to_num(ctx.feats.get("veg_total", np.zeros(ctx.n)), nan=0.0)
    plant_pt = vt >= C.FENCE_V_PLANT_MIN
    n_rescued = 0
    if _per(C.FENCE_PLANT_BY_GREEN, mod):
        from sptin_v4.vegetation.veg_engine import is_green
        plant_pt = is_green(ctx)
    else:
        # lidar: a chain-link or mesh fence is see-through, so its shape votes "plant"; where SPT
        # (trained on DALES, which has a fence class) says fence, the plant vote does not count
        pf = ctx.probs.get("dales_fence") if getattr(ctx, "probs", None) else None
        if pf is not None:
            rescue = plant_pt & (np.nan_to_num(np.asarray(pf, np.float32), nan=0.0) >= C.FENCE_SHAPE_SPT_FENCE_P)
            n_rescued = int(rescue.sum())
            plant_pt = plant_pt & ~rescue
    n_r = np.bincount(cell[raised], minlength=n_cells)
    n_p = np.bincount(cell[raised & plant_pt], minlength=n_cells)
    top = np.full(n_cells, -np.inf)
    np.maximum.at(top, cell[raised], hag[raised])
    plant_cell = n_p > C.FENCE_SHAPE_PLANT_SHARE * np.maximum(n_r, 1)
    struct = ((n_r > 0) & ~plant_cell).reshape(H, W)
    # one-cell holes inside a wall (no points there) do not break it
    empty = (np.bincount(cell, minlength=n_cells) == 0).reshape(H, W)
    struct |= ndimage.binary_closing(struct, structure=np.ones((3, 3), bool)) & empty
    topg = top.reshape(H, W)
    topg = np.where(np.isfinite(topg), topg, np.nan)
    # holes filled above carry the neighbours' height
    if np.isnan(topg[struct]).any():
        fill = ndimage.maximum_filter(np.nan_to_num(topg, nan=-1.0), size=3)
        topg = np.where(struct & np.isnan(topg), fill, topg)

    # --- 2. roof-capable body vs thin parts, per height band: a 1 m wall built against a 3 m house
    # is still thin at its own height (seen from above the two touch, but they are different things)
    disk = _disk(wmax, res)
    body = np.zeros((H, W), bool)
    thin = np.zeros((H, W), bool)
    band = C.FENCE_SHAPE_BAND_M
    t = np.nan_to_num(topg, nan=-1.0)
    for lvl in np.arange(min_h, max(float(np.nanmax(t)), min_h) + band, band / 2):
        s_b = struct & (t >= lvl - band) & (t <= lvl + band)
        if not s_b.any():
            continue
        b_b = ndimage.binary_opening(s_b, structure=disk)
        core = (t >= lvl - band / 4) & (t < lvl + band / 4)
        body |= b_b & core
        thin |= s_b & ~b_b & core
    thin &= ~body
    # smeared roof edges (drone): a thin rim right against something clearly taller is roof edge
    taller = np.zeros((H, W), bool)
    for lvl in np.arange(min_h, max(float(np.nanmax(t)), min_h) + band, band / 2):
        hi = body & (t >= lvl + C.FENCE_SHAPE_RIM_DH)
        near = ndimage.binary_dilation(hi, iterations=max(1, int(round(C.FENCE_SHAPE_HUG_M / res))))
        taller |= near & thin & (t >= lvl - band / 4) & (t < lvl + band / 4)

    # --- 3. thin pieces -> walls
    comp, m = ndimage.label(thin, structure=np.ones((3, 3), bool))
    dec = np.zeros(m + 1, object)
    dbg = np.zeros((H, W), np.uint8)
    rows = []
    if m:
        ids = np.arange(1, m + 1)
        skel = skeletonize(thin)
        length = ndimage.sum(skel, comp, ids) * res
        area = np.bincount(comp.ravel(), minlength=m + 1)[1:] * res * res
        width = area / np.maximum(length, res)
        height = ndimage.median(t, comp, ids)
        hug = ndimage.mean(taller.astype(float), comp, ids)
        # outside the scan (no points, connected to the raster border): pieces along it are cut objects
        nopts = np.bincount(cell, minlength=n_cells).reshape(H, W) == 0
        lab_o, _ = ndimage.label(nopts)
        border_ids = np.unique(np.concatenate([lab_o[0], lab_o[-1], lab_o[:, 0], lab_o[:, -1]]))
        outside = np.isin(lab_o, border_ids[border_ids > 0])
        near_out = ndimage.binary_dilation(outside, iterations=max(1, int(round(C.FENCE_SHAPE_EDGE_M / res))))
        cut = ndimage.mean(near_out.astype(float), comp, ids)
        for i in range(m):
            if length[i] < C.FENCE_SHAPE_MIN_LEN_M:
                d = "too_small"
            elif width[i] > wmax:
                d = "too_wide"
            elif cut[i] >= C.FENCE_SHAPE_MAX_CUT:
                d = "tile_edge"
            elif hug[i] >= C.FENCE_SHAPE_MAX_HUG:
                d = "building_edge"
            elif height[i] < C.FENCE_SHAPE_MIN_MEDIAN_H:
                d = "too_low"
            elif height[i] > max_h:
                d = "too_wide"
            else:
                d = "fence"
            dec[i + 1] = d
            rows.append({"length_m": length[i], "thick_m": width[i], "height_m": height[i],
                         "roof_frac": hug[i], "cut_frac": cut[i], "decision": d})
        code = {"fence": 1, "too_wide": 2, "too_low": 2, "too_small": 3, "building_edge": 4, "tile_edge": 5}
        cmap = np.zeros(m + 1, np.uint8)
        for i in range(1, m + 1):
            cmap[i] = code[dec[i]]
        dbg = cmap[comp]
    wall_cells = (dbg == 1).ravel()

    # --- 4. points
    put = pool & wall_cells[cell] & (hag >= C.FENCE_SHAPE_POINT_MIN_H) & ~plant_pt
    lab[put] = C.CLS_FENCE
    ctx.rasters["fence_debug"] = dbg
    ctx.reports["fence_debug_legend"] = {1: "wall (no roof)", 2: "too low / too tall / too wide", 3: "too short",
                                         4: "roof edge", 5: "cut by scan edge", 6: "-"}
    df = pd.DataFrame(rows)
    counts = df["decision"].value_counts().to_dict() if len(df) else {}
    ctx.reports["fence_decisions"] = counts
    ctx.reports["n_fence_points"] = int(put.sum())
    ctx.reports["fence_calibration"] = {"engine": "shape", "max_width_m": wmax, "cells_struct": int(struct.sum()),
                                        "cells_thin": int(thin.sum()), "cells_wall": int(wall_cells.sum()),
                                        "spt_fence_rescued_pts": n_rescued}
    logger.info("Fences (shape): %s | %d points", counts, int(put.sum()))
    return df
