# sptin_v4/features_v4.py
"""Per-point geometric, roughness, local multi-return, and spectral features for V4.0."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _import_v33_pca() -> Any:
    """Import V3.3 compute_pca_features, adding ./src to sys.path if needed."""
    try:
        from sptinvisualizer.preprocessing.features import compute_pca_features
        return compute_pca_features
    except ModuleNotFoundError:
        src_dir = str(Path(__file__).resolve().parent.parent / "src")
        if os.path.isdir(src_dir) and src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from sptinvisualizer.preprocessing.features import compute_pca_features
        return compute_pca_features


def quadric_roughness(pts: np.ndarray, k: int, ridge: float) -> np.ndarray:
    """pts: (M,3) float64 local coordinates in metres.
    Returns (M,) float32: RMS residual of z = ax^2+by^2+cxy+dx+ey+f fitted to each point's k neighbours."""
    tree = cKDTree(pts)
    out = np.empty(len(pts), np.float32)
    step = max(1, C.CHUNK_POINTS // 8)
    eye = ridge * np.eye(6)
    for s in range(0, len(pts), step):
        e = min(s + step, len(pts))
        _, nn = tree.query(pts[s:e], k=k, workers=-1)
        nb = pts[nn] - pts[s:e, None, :]
        dx, dy, dz = nb[..., 0], nb[..., 1], nb[..., 2]
        A = np.stack([dx * dx, dy * dy, dx * dy, dx, dy, np.ones_like(dx)], axis=-1)
        AtA = np.einsum("mki,mkj->mij", A, A) + eye
        Atb = np.einsum("mki,mk->mi", A, dz)
        coef = np.linalg.solve(AtA, Atb[..., None])[..., 0]
        res = np.einsum("mki,mi->mk", A, coef) - dz
        out[s:e] = np.sqrt(np.mean(res * res, axis=1))
    return out


def compute_point_features(ctx: PipelineContext) -> None:
    """Compute per-point 3D geometric, roughness, local multi-return, and spectral features.

    Args:
        ctx: ``PipelineContext`` after Phase 1 with ``xyz`` of shape ``(N, 3)`` float64
            in metres, ``offset`` of shape ``(3,)`` float64, ``is_ground`` of shape
            ``(N,)`` bool, ``hag`` of shape ``(N,)`` float32 in metres, ``grid``, and
            ``cell`` of shape ``(N,)`` int64.

    Returns:
        None. Mutates ``ctx.feats`` (and ``ctx.rasters["multi_return"]`` when return data
        exists) with length-``N`` float32 arrays in original point order:
        - ``nz``, ``scattering``, ``planarity``, ``linearity`` (from V3.3 PCA on the
          adaptive voxel subsample mapped back by nearest neighbour; NaN elsewhere)
        - ``rough`` (quadric RMS residual in metres; NaN for ground/low points)
        - ``exg`` (normalized Excess Green when RGB exists, else all-NaN)
        - ``multi_return`` (smoothed local multi-return share in ``[0, 1]`` over
          ``C.MULTI_RETURN_WIN_M``; all-NaN when return metadata is absent)
        - ``ndvi`` (only created when both ``nir`` and ``rgb`` exist)
        - ``exg_rel`` (ground-normalized ExG against the lower ``C.EXG_REF_GROUND_PCTL``
          percentile of ground points, only created when ``rgb`` exists; also stores
          ``exg_ref_median`` and ``exg_ref_mad`` in ``ctx.reports``)
    """
    n = ctx.n
    nz = np.full(n, np.nan, dtype=np.float32)
    scattering = np.full(n, np.nan, dtype=np.float32)
    planarity = np.full(n, np.nan, dtype=np.float32)
    linearity = np.full(n, np.nan, dtype=np.float32)
    rough = np.full(n, np.nan, dtype=np.float32)

    rough_voxel = float(np.clip(C.ROUGH_VOXEL_FACTOR * ctx.grid.res, C.ROUGH_VOXEL_M, 0.5))
    ctx.reports["rough_voxel_m"] = rough_voxel

    sel = (~ctx.is_ground) & (ctx.hag >= C.ROUGH_MIN_HAG)
    n_sel = int(np.count_nonzero(sel))
    logger.info(
        "Computing 3D PCA and quadric roughness on %d above-ground points (voxel=%.3f m)",
        n_sel,
        rough_voxel,
    )

    if n_sel > 0:
        pts = (ctx.xyz[sel] - ctx.offset).astype(np.float64)
        keys = np.floor(pts / rough_voxel).astype(np.int64)
        _, first_idx = np.unique(keys, axis=0, return_index=True)
        sub_pts = pts[first_idx]
        n_sub = int(sub_pts.shape[0])
        logger.info("Voxel subsample (%.3f m): %d -> %d points", rough_voxel, n_sel, n_sub)

        # Nearest-neighbour map from all selected points to the voxel subsample
        sub_tree = cKDTree(sub_pts)
        nn_sub = np.empty(n_sel, dtype=np.int64)
        for s in range(0, n_sel, C.CHUNK_POINTS):
            e = min(s + C.CHUNK_POINTS, n_sel)
            _, j = sub_tree.query(pts[s:e], k=1, workers=-1)
            nn_sub[s:e] = j

        # Step 1: V3.3 PCA features (normals, scattering, planarity, linearity)
        compute_pca_features = _import_v33_pca()
        pca_sub = compute_pca_features(sub_pts)
        nz[sel] = np.abs(pca_sub["normals"][:, 2])[nn_sub].astype(np.float32)
        scattering[sel] = pca_sub["scattering"][nn_sub].astype(np.float32)
        planarity[sel] = pca_sub["planarity"][nn_sub].astype(np.float32)
        linearity[sel] = pca_sub["linearity"][nn_sub].astype(np.float32)

        # Step 2: Quadric roughness
        if n_sub >= C.ROUGH_K:
            rough_sub = quadric_roughness(sub_pts, C.ROUGH_K, C.ROUGH_RIDGE)
            rough[sel] = rough_sub[nn_sub]
        else:
            logger.warning(
                "Only %d voxel points (< C.ROUGH_K=%d); leaving rough as NaN",
                n_sub,
                C.ROUGH_K,
            )

    # Step 1 (continued): exg
    if ctx.rgb is not None:
        r = ctx.rgb[:, 0].astype(np.float32)
        g = ctx.rgb[:, 1].astype(np.float32)
        b = ctx.rgb[:, 2].astype(np.float32)
        exg = ((2.0 * g - r - b) / (r + g + b + np.float32(1e-6))).astype(np.float32)
    else:
        exg = np.full(n, np.nan, dtype=np.float32)

    # Local smoothed multi-return share in [0, 1]
    if ctx.number_of_returns is not None:
        nr = np.asarray(ctx.number_of_returns)
        is_mr = np.where(nr >= 1, (nr > 1).astype(np.float32), np.nan).astype(np.float32)
        share = ctx.grid.rasterize(is_mr, ctx.cell, "mean")
        w = 2 * max(1, round(C.MULTI_RETURN_WIN_M / ctx.grid.res)) + 1
        num = uniform_filter(np.nan_to_num(share, nan=0.0).astype(np.float64), size=w)
        den = uniform_filter(np.isfinite(share).astype(np.float64), size=w)
        share_s = np.where(
            den > 0.0,
            np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0),
            np.nan,
        ).astype(np.float32)
        multi_return = ctx.grid.sample(share_s, ctx.cell).astype(np.float32)
        ctx.rasters["multi_return"] = share_s
    else:
        multi_return = np.full(n, np.nan, dtype=np.float32)

    ctx.feats["nz"] = nz
    ctx.feats["scattering"] = scattering
    ctx.feats["planarity"] = planarity
    ctx.feats["linearity"] = linearity
    ctx.feats["exg"] = exg
    ctx.feats["multi_return"] = multi_return
    ctx.feats["rough"] = rough

    # Step 3: NDVI (only if both nir and rgb exist)
    if ctx.nir is not None and ctx.rgb is not None:
        red = ctx.rgb[:, 0].astype(np.float32)
        nir = ctx.nir.astype(np.float32)
        ctx.feats["ndvi"] = ((nir - red) / (nir + red + np.float32(1e-6))).astype(np.float32)

    # Step 4: Relative greenness exg_rel against less-green ground (only if rgb exists)
    if ctx.rgb is not None:
        g_exg = exg[ctx.is_ground]
        g_exg = g_exg[np.isfinite(g_exg)]
        cut = np.percentile(g_exg, C.EXG_REF_GROUND_PCTL)
        ref = g_exg[g_exg <= cut]
        med = float(np.median(ref))
        mad = max(float(np.median(np.abs(ref - med))) * 1.4826, C.EXG_MAD_FLOOR)
        ctx.feats["exg_rel"] = ((exg - med) / mad).astype(np.float32)
        ctx.reports["exg_ref_median"] = med
        ctx.reports["exg_ref_mad"] = mad
