# sptin_v4/ground_v4.py
"""Ground mask extraction, density-adaptive DTM construction, and chunked HAG calculation."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.grid import Grid

logger = logging.getLogger("sptin_v4")


def _import_v33_ground() -> tuple[Any, Any]:
    """Import V3.3 run_ground_filtering and GroundFilterConfig, adding ./src if needed."""
    try:
        from sptinvisualizer.preprocessing.ground import GroundFilterConfig, run_ground_filtering
        return run_ground_filtering, GroundFilterConfig
    except ModuleNotFoundError:
        src_dir = str(Path(__file__).resolve().parent.parent / "src")
        if os.path.isdir(src_dir) and src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from sptinvisualizer.preprocessing.ground import GroundFilterConfig, run_ground_filtering
        return run_ground_filtering, GroundFilterConfig


def _cached_ground_filtering(ctx, gf_cfg, use_multi_return, compute):
    """Run SMRF/CSF once per (file, settings); later runs (Phase 4, export_hag, ...) load the masks.

    Key = file name, size, modification time, point count and every ground setting, so changing a
    setting or the file recomputes. Stored as packed bits (~3 MB per 22 M points) in GROUND_CACHE_DIR.
    """
    import dataclasses
    import hashlib
    import json
    from types import SimpleNamespace

    cache_dir = C.GROUND_CACHE_DIR
    if not cache_dir:
        return compute()
    try:
        st = os.stat(ctx.in_path)
        key = json.dumps({"f": os.path.basename(ctx.in_path), "size": st.st_size, "mtime": int(st.st_mtime),
                          "n": int(ctx.n), "mr": bool(use_multi_return),
                          "cfg": dataclasses.asdict(gf_cfg) if dataclasses.is_dataclass(gf_cfg) else repr(gf_cfg)},
                         sort_keys=True, default=str)
    except OSError:
        return compute()
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"{ctx.stem}_ground_{h}.npz")
    if os.path.exists(path):
        z = np.load(path)
        logger.info("Ground: loaded cached SMRF/CSF result %s", os.path.basename(path))
        n = int(ctx.n)
        return SimpleNamespace(smrf_mask=np.unpackbits(z["smrf"], count=n).astype(bool),
                               csf_mask=np.unpackbits(z["csf"], count=n).astype(bool),
                               backend_used=str(z["backend"]))
    res = compute()
    try:
        os.makedirs(cache_dir, exist_ok=True)
        n = int(ctx.n)
        sm = getattr(res, "smrf_mask", None)
        cm = getattr(res, "csf_mask", None)
        sm = np.zeros(n, bool) if sm is None else np.asarray(sm, bool)
        cm = np.zeros(n, bool) if cm is None else np.asarray(cm, bool)
        if str(res.backend_used) == "pdal":               # never cache a fallback result
            np.savez(path, smrf=np.packbits(sm), csf=np.packbits(cm), backend=str(res.backend_used))
            logger.info("Ground: cached SMRF/CSF result to %s", path)
    except Exception as exc:                               # caching must never break the run
        logger.warning("Ground cache not written: %s", exc)
    return res


def estimate_terrain_slope(xyz: np.ndarray, cell_m: float = 20.0, q: float = 2.0) -> float:
    """Typical terrain slope (rise/run) of the file, robust to buildings and trees.

    Lower envelope = 2nd-percentile z per 20 m cell (almost every 20 m cell holds some ground in
    towns, fields and forests); steepest-direction gradient between neighbouring cells, median.
    Measured: Multan 0.011 (flat village), Ouistreham crop 0.045 (its DTM median slope is 0.038),
    synthetic 5 % / 12 % planes 0.05 / 0.12.
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    ix = ((x - x.min()) / cell_m).astype(np.int64)
    iy = ((y - y.min()) / cell_m).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    key = iy * nx + ix
    order = np.lexsort((z, key))
    ks, zs = key[order], z[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    counts = np.diff(np.r_[starts, len(ks)])
    low = np.full(nx * ny, np.nan)
    pick = starts + np.minimum((counts * q / 100.0).astype(np.int64), counts - 1)
    low[ks[starts]] = zs[pick]
    low = low.reshape(ny, nx)
    gx = np.diff(low, axis=1)[:-1, :] / cell_m
    gy = np.diff(low, axis=0)[:, :-1] / cell_m
    g = np.hypot(gx, gy)                     # steepest-direction slope per 2x2 block
    g = g[np.isfinite(g)]
    return float(np.median(g)) if g.size else 0.0


def _choose_grid_res(xy: np.ndarray) -> tuple[float, float]:
    """Compute occupied 1 m area density (pts/m2) and adaptive grid resolution in metres."""
    ix_1m = np.floor(xy[:, 0]).astype(np.int64)
    iy_1m = np.floor(xy[:, 1]).astype(np.int64)
    ix_rel = ix_1m - int(ix_1m.min())
    iy_rel = iy_1m - int(iy_1m.min())
    stride = int(iy_rel.max()) + 1
    area_m2 = float(np.unique(ix_rel * stride + iy_rel).size)
    density = float(xy.shape[0]) / max(area_m2, 1.0)
    raw_res = float(
        np.clip(
            np.sqrt(C.GRID_TARGET_PTS_PER_CELL / density),
            C.GRID_RES_MIN_M,
            C.GRID_RES_MAX_M,
        )
    )
    res = round(round(raw_res / 0.05) * 0.05, 4)
    return density, res


def run_ground(ctx: PipelineContext) -> None:
    """Populate density-adaptive grid, cell indices, ground mask, DTM raster, and HAG in ``ctx``.

    Args:
        ctx: ``PipelineContext`` containing ``xyz`` of shape ``(N, 3)`` float64 in metres
            and ``orig_class`` of shape ``(N,)`` uint8.

    Returns:
        None. Mutates ``ctx`` in place to set:
        - ``ctx.grid``: ``Grid`` with density-adaptive resolution in metres.
        - ``ctx.cell``: ``(N,)`` int64 flat cell indices.
        - ``ctx.is_ground``: ``(N,)`` bool ground mask in original point order.
        - ``ctx.rasters["dtm"]``: ``(ny, nx)`` float32 filled, smoothed DTM in metres.
        - ``ctx.hag``: ``(N,)`` float32 height above ground in metres.
        - ``ctx.reports`` entries ``density_pts_m2``, ``grid_res_m``, ``ground_source``,
          ``ground_backend``, and ``ground_fraction``.
    """
    xy = ctx.xyz[:, :2]
    z = ctx.xyz[:, 2]

    density, res = _choose_grid_res(xy)
    ctx.reports["density_pts_m2"] = density
    ctx.reports["grid_res_m"] = res
    logger.info("Point density=%.2f pts/m2 -> grid_res=%.2f m", density, res)

    ctx.grid = Grid.from_points(xy, res)
    _, _, ctx.cell = ctx.grid.point_cells(xy)

    provider_mask = ctx.orig_class == C.CLS_GROUND
    provider_frac = float(np.mean(provider_mask))
    if C.USE_PROVIDER_GROUND and provider_frac >= C.PROVIDER_GROUND_MIN_FRACTION:
        is_ground = provider_mask.copy()
        ctx.reports["ground_source"] = "provider"
        ctx.reports["ground_backend"] = "provider"
        logger.info("Using provider ground class (fraction=%.3f)", provider_frac)
    else:
        run_ground_filtering, GroundFilterConfig = _import_v33_ground()
        modality_raw = ctx.reports.get("modality_raw", {})
        use_multi_return = bool(
            modality_raw.get("multi_return_available", False)
            and ctx.return_number is not None
            and ctx.number_of_returns is not None
        )
        if C.SMRF_SLOPE == "auto":
            terr = estimate_terrain_slope(ctx.xyz)
            smrf_slope = float(np.clip(C.SMRF_SLOPE_FACTOR * terr + C.SMRF_SLOPE_MARGIN,
                                       C.SMRF_SLOPE_MIN, C.SMRF_SLOPE_MAX))
            ctx.reports["terrain_slope"] = round(terr, 4)
        else:
            smrf_slope = float(C.SMRF_SLOPE)
        ctx.reports["smrf_slope"] = round(smrf_slope, 4)
        logger.info("SMRF slope %.3f (terrain slope estimate %s)", smrf_slope, ctx.reports.get("terrain_slope", "n/a"))
        gf_cfg = GroundFilterConfig(
            smrf_returns="last,only" if use_multi_return else "all",
            csf_returns="last,only" if use_multi_return else "all",
            smrf_window=float(C.SMRF_WINDOW_M),
            smrf_slope=float(smrf_slope),
            smrf_threshold=float(C.SMRF_THRESHOLD),
            smrf_scalar=float(C.SMRF_SCALAR),
            allow_fallback=True,
        )
        gf_res = _cached_ground_filtering(ctx, gf_cfg, use_multi_return, lambda: run_ground_filtering(
            ctx.xyz,
            return_number=ctx.return_number if use_multi_return else None,
            num_returns=ctx.number_of_returns if use_multi_return else None,
            config=gf_cfg,
        ))

        backend_used = str(gf_res.backend_used)
        ctx.reports["ground_backend"] = backend_used

        if backend_used != "pdal":
            msg = (
                f"Real PDAL SMRF ground filtering is required (REQUIRE_PDAL_GROUND=True), "
                f"but V3.3 run_ground_filtering used backend={backend_used!r}. "
                f"Install PDAL or set REQUIRE_PDAL_GROUND = False in sptin_v4/config.py."
            )
            if C.REQUIRE_PDAL_GROUND:
                raise RuntimeError(msg)
            logger.warning(
                "V3.3 ground filtering used fallback backend=%r instead of real PDAL SMRF.",
                backend_used,
            )

        smrf_raw = getattr(gf_res, "smrf_mask", None)
        csf_raw = getattr(gf_res, "csf_mask", None)
        smrf_mask = (
            np.asarray(smrf_raw, dtype=bool)
            if smrf_raw is not None
            else np.zeros(ctx.n, dtype=bool)
        )
        csf_mask = (
            np.asarray(csf_raw, dtype=bool)
            if csf_raw is not None
            else np.zeros(ctx.n, dtype=bool)
        )
        has_smrf = bool(smrf_mask.shape == (ctx.n,) and np.any(smrf_mask))
        has_csf = bool(csf_mask.shape == (ctx.n,) and np.any(csf_mask))

        ctx.reports["ground_smrf_fraction"] = float(smrf_mask.mean()) if has_smrf else None
        ctx.reports["ground_csf_fraction"] = float(csf_mask.mean()) if has_csf else None
        if has_smrf and C.GROUND_METHOD == "smrf":
            is_ground = smrf_mask
        elif has_smrf and has_csf:           # GROUND_METHOD == "smrf_or_csf" (V3.3 behaviour)
            is_ground = smrf_mask | csf_mask
        elif has_smrf:
            is_ground = smrf_mask
        elif has_csf:
            is_ground = csf_mask
        else:
            is_ground = np.zeros(ctx.n, dtype=bool)

        if use_multi_return and ctx.modality == "airborne_lidar":
            rn = np.asarray(ctx.return_number)
            nr = np.asarray(ctx.number_of_returns)
            last_or_only = ((rn == 1) & (nr == 1)) | ((rn == nr) & (nr > 1))
            is_ground = is_ground & last_or_only

        if is_ground.shape != (ctx.n,):
            raise RuntimeError(
                f"V3.3 ground filter returned shape {is_ground.shape}, expected ({ctx.n},)"
            )
        ctx.reports["ground_source"] = "smrf"
        logger.info(
            "Computed ground mask via backend=%s method=%s window=%.0f m (fraction=%.3f; smrf=%s csf=%s)",
            backend_used, C.GROUND_METHOD, C.SMRF_WINDOW_M, float(is_ground.mean()),
            ctx.reports["ground_smrf_fraction"], ctx.reports["ground_csf_fraction"],
        )

    if not np.any(is_ground):
        raise RuntimeError("Ground mask is empty; cannot construct DTM.")

    ctx.is_ground = is_ground

    # DTM from mean ground elevation, filled by nearest valid cell and 3x3 smoothed
    dtm = ctx.grid.rasterize(z[is_ground], ctx.cell[is_ground], "mean")
    empty = np.isnan(dtm)
    if np.any(empty):
        idx = distance_transform_edt(empty, return_distances=False, return_indices=True)
        dtm = dtm[tuple(idx)]
    dtm = uniform_filter(dtm.astype(np.float64), size=3).astype(np.float32)
    ctx.rasters["dtm"] = dtm

    # Chunked bilinear DTM sampling -> HAG in metres (float32)
    hag = np.empty(ctx.n, dtype=np.float32)
    for start in range(0, ctx.n, C.CHUNK_POINTS):
        end = min(start + C.CHUNK_POINTS, ctx.n)
        dtm_z = ctx.grid.sample_bilinear(dtm, xy[start:end])
        hag[start:end] = (z[start:end] - dtm_z.astype(np.float64)).astype(np.float32)

    ctx.hag = hag
    ctx.reports["ground_fraction"] = float(is_ground.mean())
