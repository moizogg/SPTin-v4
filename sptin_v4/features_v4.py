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


def _local_features(sub_pts: np.ndarray, k_pca: int, k_rough: int, ridge: float):
    """PCA shape features (k_pca neighbours, same maths as V3.3 compute_pca_features) and quadric roughness
    (k_rough neighbours) from ONE neighbour search, chunked over all cores. Returns (nz, scattering,
    planarity, linearity, rough) float32 arrays for ``sub_pts``."""
    from concurrent.futures import ThreadPoolExecutor

    m = len(sub_pts)
    k = min(max(k_pca, k_rough), m)
    kp = min(k_pca, m)
    tree = cKDTree(sub_pts)
    nz = np.empty(m, np.float32)
    sct = np.empty(m, np.float32)
    pln = np.empty(m, np.float32)
    lin = np.empty(m, np.float32)
    rough = np.full(m, np.nan, np.float32)
    eye = ridge * np.eye(6)
    eps = 1e-12
    do_rough = m >= k_rough

    def work(se):
        s, e = se
        _, nn = tree.query(sub_pts[s:e], k=k, workers=1)
        if k == 1:
            nn = nn[:, None]
        # --- PCA on the first k_pca neighbours (V3.3 maths)
        nb = sub_pts[nn[:, :kp]]
        cen = nb - np.mean(nb, axis=1, keepdims=True)
        cov = np.matmul(cen.transpose(0, 2, 1), cen) / float(kp)
        w, v = np.linalg.eigh(cov)
        w = np.maximum(w, 0.0)
        l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]
        nrm = v[:, :, 0]
        nz[s:e] = np.abs(nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), eps))
        ok = l1 > eps
        den = np.where(ok, l1 + eps, 1.0)
        lin[s:e] = np.clip(np.where(ok, (l1 - l2) / den, 0.0), 0.0, 1.0)
        pln[s:e] = np.clip(np.where(ok, (l2 - l3) / den, 0.0), 0.0, 1.0)
        sct[s:e] = np.clip(np.where(ok, l3 / den, 0.0), 0.0, 1.0)
        # --- quadric roughness on k_rough neighbours
        if do_rough:
            d = sub_pts[nn[:, :k_rough]] - sub_pts[s:e, None, :]
            dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
            A = np.empty(dx.shape + (6,))
            A[..., 0] = dx * dx
            A[..., 1] = dy * dy
            A[..., 2] = dx * dy
            A[..., 3] = dx
            A[..., 4] = dy
            A[..., 5] = 1.0
            At = A.transpose(0, 2, 1)
            coef = np.linalg.solve(np.matmul(At, A) + eye, np.matmul(At, dz[..., None]))
            res = np.matmul(A, coef)[..., 0] - dz
            rough[s:e] = np.sqrt(np.mean(res * res, axis=1))

    step = 50_000
    chunks = [(s, min(s + step, m)) for s in range(0, m, step)]
    with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as ex:
        list(ex.map(work, chunks))
    return nz, sct, pln, lin, rough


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
        # one voxel per point: a 1-D key in the same order as the old row-wise unique (much faster)
        kmin = keys.min(axis=0)
        span = keys.max(axis=0) - kmin + 1
        key1 = ((keys[:, 0] - kmin[0]) * span[1] + (keys[:, 1] - kmin[1])) * span[2] + (keys[:, 2] - kmin[2])
        _, first_idx = np.unique(key1, return_index=True)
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

        # Shape features (normals, scattering, planarity, linearity) + quadric roughness, one search
        f_nz, f_sct, f_pln, f_lin, f_rough = _local_features(sub_pts, C.PCA_K, C.ROUGH_K, C.ROUGH_RIDGE)
        nz[sel] = f_nz[nn_sub]
        scattering[sel] = f_sct[nn_sub]
        planarity[sel] = f_pln[nn_sub]
        linearity[sel] = f_lin[nn_sub]
        if n_sub >= C.ROUGH_K:
            rough[sel] = f_rough[nn_sub]
        else:
            logger.warning("Only %d voxel points (< C.ROUGH_K=%d); leaving rough as NaN", n_sub, C.ROUGH_K)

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
