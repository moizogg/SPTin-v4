"""Digital Terrain Model (DTM) rasterization with explicit nodata tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DTMResult:
    """Gridded Digital Terrain Model with explicit nodata mask and query API."""

    grid: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    resolution: float
    nodata_mask: np.ndarray
    coverage_fraction: float

    def query_elevation(self, xy: np.ndarray) -> np.ndarray:
        """Query DTM elevation at XY coordinates.

        Points outside the DTM extent or falling into a nodata cell strictly
        return ``np.nan`` (never 0.0).
        """
        coords = np.asarray(xy, dtype=np.float64)
        single_point = coords.ndim == 1
        if single_point:
            if coords.shape[0] != 2:
                raise ValueError(f"Expected 2D coordinate, got shape {coords.shape}.")
            coords = coords[None, :]
        elif coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Expected xy of shape (M, 2), got {coords.shape}.")

        m = coords.shape[0]
        out = np.full(m, np.nan, dtype=np.float32)
        if m == 0 or self.grid.size == 0:
            return out[0] if single_point else out

        ny, nx = self.grid.shape
        x_min, x_max = float(self.x_edges[0]), float(self.x_edges[-1])
        y_min, y_max = float(self.y_edges[0]), float(self.y_edges[-1])

        x = coords[:, 0]
        y = coords[:, 1]
        in_bounds = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= x_min)
            & (x <= x_max)
            & (y >= y_min)
            & (y <= y_max)
        )
        if not np.any(in_bounds):
            return out[0] if single_point else out

        valid_idx = np.flatnonzero(in_bounds)
        ix = np.searchsorted(self.x_edges, x[valid_idx], side="right") - 1
        iy = np.searchsorted(self.y_edges, y[valid_idx], side="right") - 1
        ix = np.clip(ix, 0, nx - 1)
        iy = np.clip(iy, 0, ny - 1)

        is_nodata = self.nodata_mask[iy, ix]
        has_data = ~is_nodata
        if np.any(has_data):
            out[valid_idx[has_data]] = self.grid[iy[has_data], ix[has_data]].astype(np.float32)

        return out[0] if single_point else out


def generate_dtm(
    xyz: np.ndarray,
    ground_mask: np.ndarray,
    resolution: float = 1.0,
) -> DTMResult:
    """Generate a median-elevation DTM from classified ground points.

    Empty cells are strictly retained as ``np.nan`` with ``nodata_mask=True``
    rather than filled with zero or unvalidated extrapolation.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")

    gmask = np.asarray(ground_mask, dtype=bool)
    if gmask.ndim != 1 or gmask.shape[0] != pts.shape[0]:
        raise ValueError(
            f"ground_mask shape {gmask.shape} does not match xyz length {pts.shape[0]}."
        )
    if resolution <= 0.0:
        raise ValueError(f"resolution must be > 0, got {resolution}.")

    res = float(resolution)
    valid_ground = gmask & np.all(np.isfinite(pts), axis=1)
    gpts = pts[valid_ground]

    if gpts.shape[0] == 0:
        grid = np.full((1, 1), np.nan, dtype=np.float32)
        nodata_mask = np.ones((1, 1), dtype=bool)
        return DTMResult(
            grid=grid,
            x_edges=np.array([0.0, res], dtype=np.float64),
            y_edges=np.array([0.0, res], dtype=np.float64),
            resolution=res,
            nodata_mask=nodata_mask,
            coverage_fraction=0.0,
        )

    x_min = float(np.min(gpts[:, 0]))
    x_max = float(np.max(gpts[:, 0]))
    y_min = float(np.min(gpts[:, 1]))
    y_max = float(np.max(gpts[:, 1]))

    nx = max(1, int(np.ceil((x_max - x_min) / res)))
    ny = max(1, int(np.ceil((y_max - y_min) / res)))
    # Ensure upper edge strictly covers x_max / y_max
    if x_min + nx * res < x_max:
        nx += 1
    if y_min + ny * res < y_max:
        ny += 1

    x_edges = x_min + np.arange(nx + 1, dtype=np.float64) * res
    y_edges = y_min + np.arange(ny + 1, dtype=np.float64) * res
    # Snap final edge to exact max if slightly below due to floating-point rounding
    x_edges[-1] = max(x_edges[-1], x_max)
    y_edges[-1] = max(y_edges[-1], y_max)

    ix = np.clip(np.floor((gpts[:, 0] - x_min) / res).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((gpts[:, 1] - y_min) / res).astype(np.int64), 0, ny - 1)
    flat_cell = iy * nx + ix

    order = np.argsort(flat_cell, kind="mergesort")
    sorted_cells = flat_cell[order]
    sorted_z = gpts[order, 2]

    boundaries = np.flatnonzero(np.diff(sorted_cells)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(sorted_cells)]))

    grid = np.full((ny, nx), np.nan, dtype=np.float32)
    for start, end in zip(starts, ends):
        cell_id = int(sorted_cells[start])
        cy, cx = divmod(cell_id, nx)
        grid[cy, cx] = np.float32(np.median(sorted_z[start:end]))

    nodata_mask = np.isnan(grid)
    coverage_fraction = float(np.mean(~nodata_mask))

    return DTMResult(
        grid=grid,
        x_edges=x_edges,
        y_edges=y_edges,
        resolution=res,
        nodata_mask=nodata_mask,
        coverage_fraction=coverage_fraction,
    )
