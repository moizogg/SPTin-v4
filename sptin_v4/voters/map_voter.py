"""Building-map voter: Overture Maps building outlines (OSM + Microsoft + Google) as building evidence.

The outlines for the file's area are downloaded once with the official ``overturemaps`` CLI,
cached on Google Drive, reprojected into the file's CRS, converted to metres and rasterized
onto ``ctx.grid``. Every failure makes the voter abstain; it never raises.

Dependencies (only needed when the voter runs): ``overturemaps`` (CLI), ``pyarrow``, ``shapely``, ``pyproj``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_dilation

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.fuser import ramp
from sptin_v4.grid import Grid

logger = logging.getLogger("sptin_v4")

ATTRIBUTION = (
    "Building footprints: Overture Maps Foundation, including data from OpenStreetMap "
    "contributors (ODbL), Microsoft and Google Open Buildings.\n"
)


def map_score(fraction_inside: np.ndarray) -> np.ndarray:
    """Log-odds building score from the share of a candidate's cells inside mapped outlines.

    Args:
        fraction_inside: (M,) share in 0..1 (NaN allowed).

    Returns:
        (M,) float32: MAP_OUTSIDE_SCORE at 0, MAP_INSIDE_SCORE at >= MAP_INSIDE_MIN_FRACTION.
    """
    return ramp(np.asarray(fraction_inside, dtype=np.float64),
                (0.0, C.MAP_INSIDE_MIN_FRACTION, C.MAP_OUTSIDE_SCORE, C.MAP_INSIDE_SCORE))


def _abstain(ctx: PipelineContext, reason: str) -> bool:
    ctx.reports["map_status"] = reason
    logger.warning("Map voter abstains: %s", reason)
    return False


def _horizontal_crs(crs):
    return crs.sub_crs_list[0] if getattr(crs, "is_compound", False) else crs


def rasterize_polygons(polys: list[tuple[np.ndarray, list[np.ndarray]]], grid: Grid) -> np.ndarray:
    """Burn polygons (metres, same frame as ``grid``) into an int32 id raster (row 0 = south).

    Args:
        polys: list of (exterior (K,2), [holes (K,2), ...]) in metres.
        grid: target grid.

    Returns:
        (ny, nx) int32 raster: polygon list index + 1 inside a polygon, 0 elsewhere.
    """
    out = np.zeros(grid.shape, dtype=np.int32)
    res = grid.res
    for pid, (ext, holes) in enumerate(polys, start=1):
        if ext.shape[0] < 3:
            continue
        c0 = int(np.floor((ext[:, 0].min() - grid.x0) / res))
        c1 = int(np.floor((ext[:, 0].max() - grid.x0) / res))
        r0 = int(np.floor((ext[:, 1].min() - grid.y0) / res))
        r1 = int(np.floor((ext[:, 1].max() - grid.y0) / res))
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, grid.nx - 1), min(r1, grid.ny - 1)
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        pts = np.column_stack([grid.x0 + (cc.ravel() + 0.5) * res, grid.y0 + (rr.ravel() + 0.5) * res])
        inside = MplPath(ext).contains_points(pts)
        for h in holes:
            if h.shape[0] >= 3:
                inside &= ~MplPath(h).contains_points(pts)
        if inside.any():
            out[rr.ravel()[inside], cc.ravel()[inside]] = pid
    return out


def _read_polygons_lonlat(path: str) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Read Overture GeoParquet geometries as lon/lat polygon rings."""
    import pyarrow.parquet as pq
    import shapely

    table = pq.read_table(path, columns=["geometry"])
    geoms = shapely.from_wkb(table.column("geometry").to_numpy(zero_copy_only=False))
    polys: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        parts = list(g.geoms) if g.geom_type == "MultiPolygon" else ([g] if g.geom_type == "Polygon" else [])
        for p in parts:
            polys.append((np.asarray(p.exterior.coords)[:, :2],
                          [np.asarray(r.coords)[:, :2] for r in p.interiors]))
    return polys


def build_map_rasters(ctx: PipelineContext) -> bool:
    """Download (or load cached) building outlines and rasterize them onto ``ctx.grid``.

    Adds ``ctx.rasters["map_inside"]`` (uint8, outlines dilated by MAP_BUFFER_M) and
    ``ctx.rasters["map_id"]`` (int32, polygon id + 1). Returns False (abstain) on any failure.
    """
    if not C.MAP_ENABLED:
        return _abstain(ctx, "disabled")
    if ctx.crs is None:
        return _abstain(ctx, "no CRS in file")
    try:
        from pyproj import Transformer
    except Exception as exc:  # noqa: BLE001
        return _abstain(ctx, f"pyproj not available: {exc}")

    try:
        hcrs = _horizontal_crs(ctx.crs)
        f = float(ctx.xy_unit_factor)
        m = C.MAP_BBOX_MARGIN_M
        xmin, ymin = ctx.xyz[:, 0].min() - m, ctx.xyz[:, 1].min() - m
        xmax, ymax = ctx.xyz[:, 0].max() + m, ctx.xyz[:, 1].max() + m
        cx = np.array([xmin, xmax, xmax, xmin]) / f
        cy = np.array([ymin, ymin, ymax, ymax]) / f
        to_ll = Transformer.from_crs(hcrs, "EPSG:4326", always_xy=True)
        lon, lat = to_ll.transform(cx, cy)
        w, s, e, n = float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat))
    except Exception as exc:  # noqa: BLE001
        return _abstain(ctx, f"bbox transform failed: {exc}")

    os.makedirs(C.MAP_CACHE_DIR, exist_ok=True)
    cache = os.path.join(C.MAP_CACHE_DIR, f"{w:.5f}_{s:.5f}_{e:.5f}_{n:.5f}.parquet")
    if os.path.exists(cache) and os.path.getsize(cache) > 0:
        ctx.reports["map_cache"] = "hit"
    else:
        ctx.reports["map_cache"] = "miss"
        exe = os.path.join(os.path.dirname(sys.executable), "overturemaps")
        if not os.path.exists(exe):
            exe = "overturemaps"
        cmd = [exe, "download", f"--bbox={w},{s},{e},{n}", "-f", "geoparquet", "--type=building", "-o", cache]
        try:
            r = subprocess.run(cmd, timeout=C.MAP_DOWNLOAD_TIMEOUT_S, capture_output=True, text=True)
            ok = r.returncode == 0 and os.path.exists(cache) and os.path.getsize(cache) > 0
            err = (r.stderr or "")[-300:]
        except Exception as exc:  # noqa: BLE001
            ok, err = False, str(exc)
        if not ok:
            if os.path.exists(cache):
                os.remove(cache)
            return _abstain(ctx, f"download failed: {err}")

    try:
        polys_ll = _read_polygons_lonlat(cache)
    except Exception as exc:  # noqa: BLE001
        return _abstain(ctx, f"could not read outlines: {exc}")
    if len(polys_ll) < C.MAP_MIN_BUILDINGS_IN_BBOX:
        return _abstain(ctx, "no map coverage")

    to_xy = Transformer.from_crs("EPSG:4326", hcrs, always_xy=True)

    def conv(ring: np.ndarray) -> np.ndarray:
        x, y = to_xy.transform(ring[:, 0], ring[:, 1])
        return np.column_stack([np.asarray(x) * f, np.asarray(y) * f])

    polys = [(conv(ext), [conv(h) for h in holes]) for ext, holes in polys_ll]
    map_id = rasterize_polygons(polys, ctx.grid)
    r = max(1, int(round(C.MAP_BUFFER_M / ctx.grid.res)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    ctx.rasters["map_id"] = map_id
    ctx.rasters["map_inside"] = binary_dilation(map_id > 0, structure=disk).astype(np.uint8)
    ctx.reports["map_status"] = "ok"
    ctx.reports["map_n_buildings"] = len(polys)
    try:
        with open(os.path.join(ctx.out_dir, "attribution.txt"), "w") as fh:
            fh.write(ATTRIBUTION)
    except OSError:
        pass
    logger.info("Map voter: %d outlines, %.1f%% of grid inside", len(polys), 100 * ctx.rasters["map_inside"].mean())
    return True
