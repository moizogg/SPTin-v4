# sptin_v4/rasters.py
"""Build 2D rasters from point features, elevations, and RGB image texture for V4.0."""

from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter, uniform_filter

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from tools.previews import hillshade

logger = logging.getLogger("sptin_v4")


def plane_residual(dsm: np.ndarray, res: float, win_m: float) -> np.ndarray:
    """RMS residual (m) of a local quadric surface fitted to the DSM in a window around every cell.

    z ~ a + b*u + c*v + d*u^2 + e*v^2 + f*u*v. Flat, pitched and domed roof facets fit closely
    (a 5 m dome: ~0.002 m); hedge and canopy tops do not (0.1-0.7 m on Ouistreham).
    Closed form: correlations with the 6 basis functions and the inverse of their constant Gram matrix.
    """
    from scipy.ndimage import correlate, uniform_filter
    w = 2 * max(1, int(round(win_m / res / 2))) + 1
    h = w // 2
    u = np.arange(-h, h + 1) * res
    U, V = np.meshgrid(u, u)
    basis = [np.ones_like(U), U, V, U * U, V * V, U * V]
    gram_inv = np.linalg.inv(np.array([[float((p * q).sum()) for q in basis] for p in basis]))
    z = dsm.astype(np.float64)
    zc = z - float(np.mean(z))                  # one global offset keeps the numbers small; must be constant
    q = np.stack([correlate(zc, bf) for bf in basis])
    fitted = np.einsum("kij,kl,lij->ij", q, gram_inv, q)
    ss = uniform_filter(zc * zc, w) * (w * w)
    return np.sqrt(np.maximum(ss - fitted, 0.0) / (w * w)).astype(np.float32)


def build_rasters(ctx: PipelineContext) -> None:
    """Populate 2D rasters in ``ctx.rasters`` using points with ``hag >= C.NOISE_LOW_HAG``.

    Args:
        ctx: ``PipelineContext`` after Phases 1 and 2 with ``grid``, ``cell``,
            ``rasters["dtm"]`` of shape ``(ny, nx)`` float32 in metres, ``hag`` of
            shape ``(N,)`` float32 in metres, and ``feats["rough"]``.

    Returns:
        None. Mutates ``ctx.rasters`` (and ``ctx.feats["texture_rel"]`` when texture is
        computed) in place, adding south-up ``(ny, nx)`` arrays:
        - ``dsm``: float32 max elevation in metres, empty cells filled with ``dtm``.
        - ``ndsm``: float32 ``max(dsm - dtm, 0)`` in metres.
        - ``count``: float32 valid point count per cell.
        - ``rough``: float32 mean ``feats["rough"]`` over points with ``hag >= C.CAND_MIN_HAG``.
        - ``penetration``: float32 height-adaptive share of a cell's points below
          ``dsm - clip(C.PENETRATION_GAP_FRAC * ndsm, C.PENETRATION_GAP_MIN_M, C.PENETRATION_GAP_M)``
          (NaN where empty or ``ndsm < 2 * C.PENETRATION_GAP_MIN_M``).
        - ``step_edge``: float32 0/1 mask of sharp elevation drops using ``C.STEP_SEARCH_M``.
        - ``jump``: float32 3x3 local DSM range in metres.
        - ``hillshade``: float32 shaded relief in ``[0, 1]``.
        - ``rgb``: ``(ny, nx, 3)`` uint8 mean colour of top points (only when ``ctx.rgb`` exists).
        - ``ndvi``, ``exg_rel``: float32 mean over top points (only when present in ``ctx.feats``).
        - ``texture``, ``texture_rel``: float32 local grayscale std and ground-normalized
          texture (only when ``rgb`` exists and ``grid.res <= C.TEXTURE_MAX_RES_M``; also
          stores ``texture_ref_median`` and ``texture_ref_mad`` in ``ctx.reports``).
    """
    grid = ctx.grid
    dtm = ctx.rasters["dtm"]
    valid = ctx.hag >= C.NOISE_LOW_HAG
    v_idx = np.flatnonzero(valid)
    v_z = ctx.xyz[v_idx, 2]
    v_hag = ctx.hag[v_idx]
    v_cell = ctx.cell[v_idx]

    logger.info(
        "Building %.2f m rasters on %d valid points (grid=%s)",
        grid.res,
        v_idx.size,
        grid.shape,
    )

    dsm_raw = grid.rasterize(v_z, v_cell, "max")
    # small empty cells (scan stripes, thin files) take the nearest surface value; only larger gaps
    # (water, outside the scan) drop to the ground. Dropping every empty cell to the ground punched fake
    # "holes" into roofs that sliced them apart on thin files.
    hole = np.isnan(dsm_raw)
    dsm_fill = dsm_raw
    if hole.any() and (~hole).any():
        dist, near = distance_transform_edt(hole, return_distances=True, return_indices=True)
        small = hole & (dist * grid.res <= C.DSM_HOLE_FILL_M)
        dsm_fill = np.where(small, dsm_raw[tuple(near)], dsm_raw)
    dsm = np.where(np.isnan(dsm_fill), dtm, dsm_fill).astype(np.float32)
    ndsm = np.maximum(dsm - dtm, np.float32(0.0)).astype(np.float32)
    count = grid.rasterize(np.ones(v_idx.size, dtype=np.float32), v_cell, "count")

    cand_m = v_hag >= C.CAND_MIN_HAG
    rough = grid.rasterize(ctx.feats["rough"][v_idx[cand_m]], v_cell[cand_m], "mean")

    pt_dsm = grid.sample(dsm, v_cell)
    # Penetration compares each point with the highest point in a small window (a single 25 cm
    # cell holds only a few points, so per-cell maxima miss the canopy top above them).
    pen_w = 2 * max(1, round(C.PENETRATION_WIN_M / grid.res / 2)) + 1
    dsm_win = maximum_filter(dsm, size=pen_w)
    pt_top = grid.sample(dsm_win, v_cell)
    gap = np.clip(
        C.PENETRATION_GAP_FRAC * ndsm,
        C.PENETRATION_GAP_MIN_M,
        C.PENETRATION_GAP_M,
    )
    pt_gap = grid.sample(gap, v_cell)
    below_gap = (v_z < (pt_top.astype(np.float64) - pt_gap.astype(np.float64))).astype(np.float32)
    penetration = grid.rasterize(below_gap, v_cell, "mean")
    penetration[ndsm < (2.0 * C.PENETRATION_GAP_MIN_M)] = np.nan

    # reach at least STEP_SEARCH_M whatever the cell size (rounding down made coarse grids, i.e. thin
    # files, miss smeared roof edges)
    step_win = 2 * max(1, int(np.ceil(C.STEP_SEARCH_M / grid.res - 1e-6))) + 1
    step_edge = (
        ((dsm - minimum_filter(dsm, size=step_win)) >= C.STEP_DROP_M)
        & (ndsm >= C.CAND_MIN_HAG)
    ).astype(np.float32)
    jump = (maximum_filter(dsm, size=3) - minimum_filter(dsm, size=3)).astype(np.float32)

    ctx.rasters["dsm"] = dsm
    ctx.rasters["ndsm"] = ndsm
    ctx.rasters["count"] = count
    ctx.rasters["rough"] = rough
    ctx.rasters["penetration"] = penetration
    ctx.rasters["step_edge"] = step_edge
    ctx.rasters["jump"] = jump
    ctx.rasters["hillshade"] = hillshade(dsm, grid.res)
    # cells without points would drop to ground level and look "bumpy": give them the nearest surface value
    empty = np.isnan(dsm_raw)
    if empty.any() and (~empty).any():
        near = distance_transform_edt(empty, return_distances=False, return_indices=True)
        dsm_surf = dsm_raw[tuple(near)]
    else:
        dsm_surf = dsm
    ctx.rasters["plane_res"] = plane_residual(dsm_surf, grid.res, C.PLANE_WIN_M)

    # Top points: z >= dsm[cell] - C.TOP_LAYER_M
    top_m = v_z >= (pt_dsm.astype(np.float64) - C.TOP_LAYER_M)
    top_idx = v_idx[top_m]
    top_cell = v_cell[top_m]

    if ctx.rgb is not None:
        rgb_ch = []
        for ch in range(3):
            ch_mean = grid.rasterize(ctx.rgb[top_idx, ch], top_cell, "mean")
            ch_u8 = np.clip(np.rint(np.nan_to_num(ch_mean, nan=0.0)), 0.0, 255.0).astype(np.uint8)
            rgb_ch.append(ch_u8)
        ctx.rasters["rgb"] = np.stack(rgb_ch, axis=-1)

    if "ndvi" in ctx.feats:
        ctx.rasters["ndvi"] = grid.rasterize(ctx.feats["ndvi"][top_idx], top_cell, "mean")

    if "exg_rel" in ctx.feats:
        ctx.rasters["exg_rel"] = grid.rasterize(ctx.feats["exg_rel"][top_idx], top_cell, "mean")

    # Image texture (only when RGB exists and grid resolution <= C.TEXTURE_MAX_RES_M)
    if "rgb" in ctx.rasters and grid.res <= C.TEXTURE_MAX_RES_M:
        rgb_f = ctx.rasters["rgb"].astype(np.float32)
        gray = rgb_f.mean(axis=2)
        valid_tex = ctx.rasters["count"] > 0
        w_tex = 2 * max(1, round(C.TEXTURE_WIN_M / grid.res / 2)) + 1
        g = np.where(valid_tex, gray, 0.0)
        m = uniform_filter(valid_tex.astype(np.float32), w_tex)
        mean = uniform_filter(g, w_tex) / np.maximum(m, 1e-6)
        mean2 = uniform_filter(g * g, w_tex) / np.maximum(m, 1e-6)
        tex = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
        tex[~valid_tex] = np.nan
        ground_cells = valid_tex & (ctx.rasters["ndsm"] < 0.3)
        gt = tex[ground_cells]
        gt = gt[np.isfinite(gt)]
        if gt.size == 0:        # no open ground in the file (a scrap of canopy): measure against everything
            gt = tex[np.isfinite(tex)]
        if gt.size == 0:
            return
        ref = gt[gt <= np.percentile(gt, C.EXG_REF_GROUND_PCTL)]
        med = float(np.nanmedian(ref))
        mad = max(float(np.nanmedian(np.abs(ref - med))) * 1.4826, C.TEXTURE_MAD_FLOOR)
        ctx.rasters["texture"] = tex.astype(np.float32)
        ctx.rasters["texture_rel"] = ((tex - med) / mad).astype(np.float32)
        ctx.reports["texture_ref_median"] = med
        ctx.reports["texture_ref_mad"] = mad
        ctx.feats["texture_rel"] = grid.sample(ctx.rasters["texture_rel"], ctx.cell).astype(np.float32)
