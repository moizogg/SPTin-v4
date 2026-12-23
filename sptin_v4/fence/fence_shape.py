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


def _sheet_thickness(ctx, pool: np.ndarray, pc: np.ndarray, cid: int) -> float:
    """How thick a piece really is, from its points: median over sample points of the smallest spread
    (std) of the points within 1 m around them, seen from above. A mesh fence is a sheet (~0.1-0.2 m,
    lidar noise included); a hedge fills a volume (>= 0.25 m)."""
    from scipy.spatial import cKDTree
    idx = np.flatnonzero(pool & (pc == cid) & (ctx.hag >= C.FENCE_SHAPE_POINT_MIN_H))
    if idx.size < 8:
        return np.inf
    P = ctx.xyz[idx, :2] - ctx.xyz[idx, :2].mean(0)
    tree = cKDTree(P)
    rng = np.random.default_rng(0)
    out = []
    for j in rng.choice(idx.size, min(C.FENCE_SHAPE_THICK_SAMPLES, idx.size), replace=False):
        nb = tree.query_ball_point(P[j], C.FENCE_SHAPE_THICK_R_M)
        if len(nb) < 8:
            continue
        Q = P[nb] - P[nb].mean(0)
        out.append(np.sqrt(max(np.linalg.eigvalsh(Q.T @ Q / len(Q))[0], 0.0)))
    return float(np.median(out)) if out else np.inf


def _label_by_height(mask: np.ndarray, t: np.ndarray, dz: float):
    """Connected pieces of ``mask`` (8-neighbours) that only join where neighbouring tops differ by at
    most ``dz``: a 2 m fence crossed by a wire or touching a gantry stays its own piece."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    H, W = mask.shape
    idx = np.full(mask.shape, -1, np.int64)
    nz = np.flatnonzero(mask.ravel())
    idx.ravel()[nz] = np.arange(nz.size)
    a_l, b_l = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = 0, H - dy
        x0, x1 = max(0, -dx), W - max(0, dx)
        A = (slice(y0, y1), slice(x0, x1))
        B = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
        ok = mask[A] & mask[B] & (np.abs(t[A] - t[B]) <= dz)
        a_l.append(idx[A][ok]); b_l.append(idx[B][ok])
    a_, b_ = np.concatenate(a_l), np.concatenate(b_l)
    g = coo_matrix((np.ones(a_.size), (a_, b_)), shape=(nz.size, nz.size))
    k, lab = connected_components(g, directed=False)
    comp = np.zeros(mask.shape, np.int64)
    comp.ravel()[nz] = lab + 1
    return comp, int(k)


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
        plant_pt = is_green(ctx, by_colour_only=True)       # green things are no fence, whatever their shape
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
    green_mode = bool(_per(C.FENCE_PLANT_BY_GREEN, mod))
    # lidar: see-through mesh fences vote "plant" by shape, so plant cells stay in and each thin piece
    # is judged by how thin it really is (drone: plants are known by colour and kept out)
    struct = ((n_r > 0) & (~plant_cell | (not green_mode))).reshape(H, W)
    green_share = np.zeros(n_cells)
    if ctx.rgb is not None and not green_mode:
        from sptin_v4.vegetation.veg_engine import is_green
        green_share = np.bincount(cell[raised & is_green(ctx)], minlength=n_cells) / np.maximum(n_r, 1)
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
    band = C.FENCE_SHAPE_BAND_M
    t = np.nan_to_num(topg, nan=-1.0)
    levels = list(np.arange(min_h, max(float(np.nanmax(t)), min_h) + band, band / 2))
    # every height band x raster block is an independent job (all cores). An opening with a disk of
    # radius r only looks 2r cells around a cell, so each block is processed with a 2r halo and only
    # its own cells are kept: identical to running the opening on the whole raster. Blocks without
    # structure in a band are skipped (tall bands are nearly empty on large areas).
    from sptin_v4.parallel import grid_blocks, pmap
    blocks = grid_blocks(H, W, 512)
    halo = 2 * (disk.shape[0] // 2) + 1

    def open_job(job):
        lvl, (r0, r1, c0, c1) = job
        R0, R1, C0, C1 = max(r0 - halo, 0), min(r1 + halo, H), max(c0 - halo, 0), min(c1 + halo, W)
        tt = t[R0:R1, C0:C1]
        s_b = struct[R0:R1, C0:C1] & (tt >= lvl - band) & (tt <= lvl + band)
        sl = (slice(r0 - R0, r1 - R0), slice(c0 - C0, c1 - C0))
        if not s_b[sl].any():       # both outputs are subsets of s_b in this block
            return None
        b_b = ndimage.binary_opening(s_b, structure=disk)
        core = (tt >= lvl - band / 4) & (tt < lvl + band / 4)
        return (r0, r1, c0, c1, (b_b & core)[sl], (s_b & ~b_b & core)[sl])

    body = np.zeros((H, W), bool)
    thin = np.zeros((H, W), bool)
    for r in pmap(open_job, [(lvl, b) for lvl in levels for b in blocks]):
        if r is None:
            continue
        r0, r1, c0, c1, bb, th = r
        body[r0:r1, c0:c1] |= bb
        thin[r0:r1, c0:c1] |= th
    thin &= ~body
    # smeared roof edges (drone): a thin rim right against something clearly taller is roof edge
    k_hug = max(1, int(round(C.FENCE_SHAPE_HUG_M / res)))

    def hug_job(job):
        lvl, (r0, r1, c0, c1) = job
        R0, R1, C0, C1 = max(r0 - k_hug, 0), min(r1 + k_hug, H), max(c0 - k_hug, 0), min(c1 + k_hug, W)
        tt = t[R0:R1, C0:C1]
        sl = (slice(r0 - R0, r1 - R0), slice(c0 - C0, c1 - C0))
        want = thin[r0:r1, c0:c1] & (tt[sl] >= lvl - band / 4) & (tt[sl] < lvl + band / 4)
        if not want.any():
            return None
        hi = body[R0:R1, C0:C1] & (tt >= lvl + C.FENCE_SHAPE_RIM_DH)
        if not hi.any():
            return None
        near = ndimage.binary_dilation(hi, iterations=k_hug)
        return (r0, r1, c0, c1, near[sl] & want)

    taller = np.zeros((H, W), bool)
    for r in pmap(hug_job, [(lvl, b) for lvl in levels for b in blocks]):
        if r is not None:
            r0, r1, c0, c1, tw = r
            taller[r0:r1, c0:c1] |= tw

    # --- 3. thin pieces -> walls
    dz = _per(C.FENCE_SHAPE_JOIN_DZ_M, mod)
    comp, m = _label_by_height(thin, t, dz if dz is not None else np.inf)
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
        pshare = ndimage.mean(plant_cell.reshape(H, W).astype(float), comp, ids)
        # a fence or wall stands on the ground: its cells have points low down too; a wire hangs free
        # vertical spread of the piece's points: a fence/wall is a sheet from low down to its top, a
        # wire is a thin band (lidar often misses a mesh's lower part, so the sheet need not reach the ground)
        pc_ = comp.ravel()[cell]
        sel = pool & (pc_ > 0) & (hag >= C.FENCE_SHAPE_POINT_MIN_H)
        qq = pd.Series(hag[sel]).groupby(pc_[sel]).quantile([0.05, 0.95]).unstack()
        span = np.zeros(m)
        span[qq.index.values - 1] = (qq[0.95] - qq[0.05]).values
        lshare = span / np.maximum(height, 0.1)
        gshare = ndimage.mean(green_share.reshape(H, W), comp, ids)
        mesh_w = max(C.FENCE_SHAPE_MESH_MAX_W_M, 1.5 * res)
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
            elif span[i] < min(C.FENCE_SHAPE_MIN_SPAN_M, C.FENCE_SHAPE_MIN_SPAN_FRAC * height[i]):
                d = "hanging"
            elif pshare[i] > 0.5 and not (width[i] <= mesh_w and length[i] >= C.FENCE_SHAPE_MESH_MIN_LEN_M
                                          and gshare[i] < C.FENCE_SHAPE_MESH_MAX_GREEN
                                          and _sheet_thickness(ctx, pool, pc_, i + 1) <= C.FENCE_SHAPE_MESH_MAX_THICK_M):
                d = "plant"
            else:
                d = "fence"
            dec[i + 1] = d
            rows.append({"length_m": length[i], "thick_m": width[i], "height_m": height[i],
                         "roof_frac": hug[i], "cut_frac": cut[i], "plant_share": pshare[i], "span_m": span[i], "decision": d})
        code = {"fence": 1, "too_wide": 2, "too_low": 2, "too_small": 3, "building_edge": 4, "tile_edge": 5, "plant": 6, "hanging": 2}
        cmap = np.zeros(m + 1, np.uint8)
        for i in range(1, m + 1):
            cmap[i] = code[dec[i]]
        dbg = cmap[comp]
    wall_cells = (dbg == 1).ravel()

    # --- 4. points
    put = pool & wall_cells[cell] & (hag >= C.FENCE_SHAPE_POINT_MIN_H)
    if green_mode:
        put &= ~plant_pt
    lab[put] = C.CLS_FENCE
    ctx.rasters["fence_debug"] = dbg
    ctx.reports["fence_debug_legend"] = {1: "wall (no roof)", 2: "too low / too tall / too wide / hanging (wire)", 3: "too short",
                                         4: "roof edge", 5: "cut by scan edge", 6: "plant (hedge)"}
    df = pd.DataFrame(rows)
    counts = df["decision"].value_counts().to_dict() if len(df) else {}
    ctx.reports["fence_decisions"] = counts
    ctx.reports["n_fence_points"] = int(put.sum())
    ctx.reports["fence_calibration"] = {"engine": "shape", "max_width_m": wmax, "cells_struct": int(struct.sum()),
                                        "cells_thin": int(thin.sum()), "cells_wall": int(wall_cells.sum()),
                                        "spt_fence_rescued_pts": n_rescued}
    logger.info("Fences (shape): %s | %d points", counts, int(put.sum()))
    return df
