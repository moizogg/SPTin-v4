# sptin_v4/ground_v4.py
"""Ground mask extraction, density-adaptive DTM construction, and chunked HAG calculation."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter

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


def _cached_ground_filtering(ctx, gf_cfg, use_multi_return, compute, view=""):
    """Run SMRF/CSF once per (file, settings); later runs (Phase 4, export_hag, ...) load the masks.

    Key = file name, size, modification time, point count and every ground setting, so changing a
    setting or the file recomputes (``view`` names a changed height, see ``_steep_ground``). Stored as packed bits (~3 MB per 22 M points) in GROUND_CACHE_DIR.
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
        what = {"f": os.path.basename(ctx.in_path), "size": st.st_size, "mtime": int(st.st_mtime),
                "n": int(ctx.n), "mr": bool(use_multi_return),
                "cfg": dataclasses.asdict(gf_cfg) if dataclasses.is_dataclass(gf_cfg) else repr(gf_cfg)}
        if view:
            what["view"] = view
        key = json.dumps(what, sort_keys=True, default=str)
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


def terrain_trend(xyz: np.ndarray, cell_m: float = 20.0, q: float = 2.0, smooth_m: float = 60.0) -> np.ndarray:
    """Height of the large-scale hill under every point, (N,) float64.

    Low point (2nd percentile) of each 20 m cell -> robust quadratic surface -> plus what is left of the
    low points, smoothed over 60 m, so that large files with several hills are followed as well.
    """
    x, y, z = xyz[:, 0] - xyz[:, 0].min(), xyz[:, 1] - xyz[:, 1].min(), xyz[:, 2]
    ix, iy = (x / cell_m).astype(np.int64), (y / cell_m).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    key = iy * nx + ix
    order = np.lexsort((z, key))
    ks, zs = key[order], z[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    counts = np.diff(np.r_[starts, len(ks)])
    low = np.full(nx * ny, np.nan)
    low[ks[starts]] = zs[starts + np.minimum((counts * q / 100.0).astype(np.int64), counts - 1)]
    low = low.reshape(ny, nx)
    size = max(nx, ny) * cell_m

    def terms(u, v):
        u, v = u / size, v / size
        return np.stack([np.ones_like(u), u, v, u * v, u * u, v * v], axis=-1)

    cy, cx = np.nonzero(np.isfinite(low))
    a, b, w = terms((cx + 0.5) * cell_m, (cy + 0.5) * cell_m), low[cy, cx], np.ones(len(cx))
    for _ in range(20):                      # low weight for cells that hold no ground at all
        coef = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        left = b - a @ coef
        w = 1.0 / np.sqrt(1.0 + (left / (2.0 * (1.48 * np.median(np.abs(left)) + 0.1))) ** 2)
    rest, have = np.zeros((ny, nx)), np.zeros((ny, nx))
    rest[cy, cx], have[cy, cx] = left * w, w
    sig = smooth_m / cell_m
    rest = gaussian_filter(rest, sig, mode="nearest") / np.maximum(gaussian_filter(have, sig, mode="nearest"), 1e-6)
    out = np.empty(len(z))
    for i in range(0, len(z), C.CHUNK_POINTS):
        j = slice(i, i + C.CHUNK_POINTS)
        out[j] = terms(x[j], y[j]) @ coef + map_coordinates(
            rest, [y[j] / cell_m - 0.5, x[j] / cell_m - 0.5], order=1, mode="nearest")
    return out


def _ground_islands(ctx, ground: np.ndarray, S: dict) -> np.ndarray:
    """Ground points on something one cannot walk onto: a patch whose neighbouring ground, wherever there is
    any within a few metres, lies clearly lower on every side. Real terraces meet the hill on one side."""
    from scipy.ndimage import find_objects, label
    cell = 1.0
    ij = np.floor((ctx.xyz[:, :2] - ctx.xyz[:, :2].min(0)) / cell).astype(np.int64)
    ny, nx = int(ij[:, 1].max()) + 1, int(ij[:, 0].max()) + 1
    flat = ij[:, 1] * nx + ij[:, 0]
    cnt = np.bincount(flat[ground], minlength=nx * ny)
    z0 = ctx.xyz[:, 2].min()
    h = np.where(cnt > 0, np.bincount(flat[ground], weights=ctx.xyz[ground, 2] - z0, minlength=nx * ny)
                 / np.maximum(cnt, 1), np.nan).reshape(ny, nx)
    # cells belong together while the step between them is walkable
    big = np.full((2 * ny - 1, 2 * nx - 1), False)
    big[::2, ::2] = np.isfinite(h)
    big[1::2, ::2] = np.abs(np.diff(h, axis=0)) <= 1.0
    big[::2, 1::2] = np.abs(np.diff(h, axis=1)) <= 1.0
    lab = label(big)[0][::2, ::2]
    area = np.bincount(lab.ravel()) * cell * cell
    bad = np.zeros(len(area), bool)
    k = int(round(S["island_look_m"] / cell))
    boxes = find_objects(lab)
    for i in np.flatnonzero((area >= 1.0) & (area <= S["island_max_m2"])):
        if i == 0:
            continue
        sl = tuple(slice(max(s.start - k, 0), s.stop + k) for s in boxes[i - 1])
        m = lab[sl] == i
        dist, (jy, jx) = distance_transform_edt(~m, return_indices=True)
        # other patches of at least the same size count as the ground to compare with
        other = (lab[sl] > 0) & ~m & (dist * cell <= S["island_look_m"]) & (area[lab[sl]] >= min(area[i], 50.0))
        if other.sum() < 8:
            continue
        cy, cx = np.nonzero(other)
        my, mx = np.nonzero(m)
        turn = np.arctan2(cy - my.mean(), cx - mx.mean())
        sides = np.unique(np.floor((turn + np.pi) / (np.pi / 4)).astype(int) % 8).size
        lower = h[sl][jy, jx][other] - h[sl][other] >= S["island_min_m"]
        bad[i] = sides >= 5 and lower.mean() >= S["island_min_lower"]
    return bad[lab.ravel()][flat] & ground


def _steep_ground(ctx, mask, gf_cfg, run) -> np.ndarray:
    """Drone data on a hill: take roofs, bushes and trees out of the ground mask.

    A steep file needs a large SMRF slope, and with it a roof or a hedge beside the slope passes as ground.
    So SMRF runs twice more with the small slope that fits the terrain once the hill itself is taken out:
    on the real heights (keeps roads cut into the hill) and on the heights without the hill (keeps ridges).
    A point stays ground when either view agrees. Ground is only removed, never added.
    """
    import dataclasses

    S = C.STEEP_GROUND
    terr = float(ctx.reports.get("terrain_slope", 0.0))
    if not S["enabled"] or ctx.modality != "uav_photogrammetry" or terr < S["min_terrain_slope"]:
        return mask
    flat = ctx.xyz.copy()
    flat[:, 2] -= terrain_trend(ctx.xyz)
    slope = max(C.SMRF_SLOPE_FACTOR * estimate_terrain_slope(flat) + C.SMRF_SLOPE_MARGIN, C.SMRF_SLOPE_MIN)
    if slope >= gf_cfg.smrf_slope:
        return mask
    cfg = dataclasses.replace(gf_cfg, smrf_slope=float(slope))
    keep = np.zeros(ctx.n, bool)
    for xyz, view in ((ctx.xyz, "real"), (flat, "without_hill")):
        res = run(cfg, xyz, view)
        if str(res.backend_used) != "pdal":
            return mask
        keep |= np.asarray(res.smrf_mask, bool)
    out = mask & keep
    if out.any():
        out &= ~_ground_islands(ctx, out, S)
    if not out.any():
        return mask
    ctx.reports["steep_ground"] = {"slope": round(slope, 3), "removed_points": int((mask & ~out).sum())}
    logger.info("Steep ground: %s", ctx.reports["steep_ground"])
    return out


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
        def run_filter(cfg, xyz, view=""):
            if C.PDAL_EXE:
                return _pdal_cli_ground(ctx, cfg, use_multi_return, xyz)
            return _cached_ground_filtering(ctx, cfg, use_multi_return, lambda: run_ground_filtering(
                xyz,
                return_number=ctx.return_number if use_multi_return else None,
                num_returns=ctx.number_of_returns if use_multi_return else None,
                config=cfg,
            ), view)

        gf_res = run_filter(gf_cfg, ctx.xyz)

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

        if has_smrf and backend_used == "pdal":
            is_ground = _steep_ground(ctx, is_ground, gf_cfg, run_filter)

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


def _pdal_cli_ground(ctx, gf_cfg, use_multi_return, xyz):
    """SMRF (and CSF when GROUND_METHOD needs it) through the PDAL command line (``pdal.exe pipeline``),
    for the Windows viewer, which ships PDAL as an executable and not as Python bindings.

    Points are written to a scratch LAS with a ``rowid`` extra dimension; the result is mapped back by that
    id, so the order PDAL writes in does not matter. Every row must come back exactly once."""
    import json
    import subprocess
    from types import SimpleNamespace

    import laspy

    scratch = C.SCRATCH_DIR or ctx.out_dir
    os.makedirs(scratch, exist_ok=True)
    n = int(ctx.n)
    if n >= 2**32:
        raise RuntimeError("too many points for a uint32 row id")
    hdr = laspy.LasHeader(point_format=6, version="1.4")   # extra bytes are only standard in LAS 1.4
    hdr.offsets = xyz.min(0)
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.add_extra_dim(laspy.ExtraBytesParams(name="rowid", type=np.uint32))
    src = os.path.join(scratch, "ground_in.las")
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.rowid = np.arange(n, dtype=np.uint32)
    las.classification = np.ones(n, np.uint8)
    if use_multi_return:
        las.return_number = np.clip(ctx.return_number, 1, 15).astype(np.uint8)
        las.number_of_returns = np.clip(ctx.number_of_returns, 1, 15).astype(np.uint8)
    else:
        las.return_number = np.ones(n, np.uint8)
        las.number_of_returns = np.ones(n, np.uint8)
    las.write(src)
    del las

    def run(stage: dict, tag: str) -> np.ndarray:
        out = os.path.join(scratch, f"ground_{tag}.las")
        pipe = {"pipeline": [{"type": "readers.las", "filename": src, "extra_dims": "rowid=uint32"},
                             {"type": "filters.assign", "value": "Classification = 1"},
                             stage,
                             {"type": "writers.las", "filename": out, "extra_dims": "rowid=uint32",
                              "minor_version": 4, "dataformat_id": 6}]}
        pj = os.path.join(scratch, f"ground_{tag}.json")
        with open(pj, "w") as fh:
            json.dump(pipe, fh)
        r = subprocess.run([C.PDAL_EXE, "pipeline", pj, "--nostream"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"pdal {tag} failed ({r.returncode}): {r.stderr.strip()[-800:]}")
        res = laspy.read(out)
        rid = np.asarray(res.rowid, dtype=np.int64)
        if rid.size != n or np.bincount(rid, minlength=n).max(initial=0) != 1 or rid.max() >= n:
            raise RuntimeError(f"pdal {tag}: rows did not come back one-to-one ({rid.size} of {n})")
        mask = np.zeros(n, bool)
        mask[rid] = np.asarray(res.classification) == 2
        for f in (out, pj):
            try:
                os.remove(f)
            except OSError:
                pass
        return mask

    smrf = {"type": "filters.smrf", "slope": float(gf_cfg.smrf_slope), "window": float(gf_cfg.smrf_window),
            "threshold": float(gf_cfg.smrf_threshold), "scalar": float(gf_cfg.smrf_scalar),
            "cell": float(gf_cfg.smrf_cell)}
    if use_multi_return:
        smrf["returns"] = gf_cfg.smrf_returns
    smrf_mask = run(smrf, "smrf")
    csf_mask = np.zeros(n, bool)
    if C.GROUND_METHOD != "smrf":
        csf = {"type": "filters.csf", "resolution": float(gf_cfg.csf_resolution),
               "rigidness": int(gf_cfg.csf_rigidness), "threshold": float(gf_cfg.csf_threshold),
               "smooth": bool(gf_cfg.csf_smooth), "step": float(gf_cfg.csf_step)}
        if use_multi_return:
            csf["returns"] = gf_cfg.csf_returns
        csf_mask = run(csf, "csf")
    try:
        os.remove(src)
    except OSError:
        pass
    return SimpleNamespace(smrf_mask=smrf_mask, csf_mask=csf_mask, backend_used="pdal")
