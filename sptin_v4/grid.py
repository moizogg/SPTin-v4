# sptin_v4/grid.py
"""25 cm 2D raster grid and vectorized point <-> cell mapping for SPTinVisualizer V4.0.

Raster convention (R13): row 0 is the SOUTH edge (smallest y) and column 0 is the
WEST edge (smallest x).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")


@dataclass(frozen=True)
class Grid:
    """Regular 2D XY raster grid in metres with row 0 at the south edge.

    Attributes:
        x0: West edge coordinate in metres (float64).
        y0: South edge coordinate in metres (float64).
        res: Cell size in metres (float64).
        nx: Number of columns (west to east).
        ny: Number of rows (south to north).
    """

    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    @property
    def shape(self) -> tuple[int, int]:
        """Return raster shape ``(ny, nx)`` with row 0 at the south edge."""
        return (self.ny, self.nx)

    @classmethod
    def from_points(cls, xy: np.ndarray, res: float = C.GRID_RES_M) -> Grid:
        """Build a Grid covering all 2D points.

        Args:
            xy: Array of shape ``(N, 2)`` in metres (float64).
            res: Grid cell size in metres.

        Returns:
            Grid spanning ``xy`` with ``x0, y0`` snapped down to multiples of ``res``.
        """
        xy_arr = np.asarray(xy, dtype=np.float64)
        if xy_arr.ndim != 2 or xy_arr.shape[1] != 2 or xy_arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, 2) xy array, got shape {xy_arr.shape}")
        res_f = float(res)
        if res_f <= 0.0:
            raise ValueError(f"Grid resolution must be positive, got {res_f}")

        x_min = float(np.min(xy_arr[:, 0]))
        y_min = float(np.min(xy_arr[:, 1]))
        x_max = float(np.max(xy_arr[:, 0]))
        y_max = float(np.max(xy_arr[:, 1]))

        x0 = float(np.floor(x_min / res_f) * res_f)
        y0 = float(np.floor(y_min / res_f) * res_f)
        nx = int(np.floor((x_max - x0) / res_f)) + 1
        ny = int(np.floor((y_max - y0) / res_f)) + 1
        logger.debug("Created Grid(x0=%.3f, y0=%.3f, res=%.3f, nx=%d, ny=%d)", x0, y0, res_f, nx, ny)
        return cls(x0=x0, y0=y0, res=res_f, nx=nx, ny=ny)

    def point_cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map 2D point coordinates to clipped grid column, row, and flat indices.

        Args:
            xy: Array of shape ``(N, 2)`` in metres (float64).

        Returns:
            Tuple ``(ix, iy, flat)`` each of shape ``(N,)`` with ``ix`` and ``iy`` as
            int64 column/row indices (row 0 = south) and ``flat = iy * nx + ix`` as int64.
        """
        xy_arr = np.asarray(xy, dtype=np.float64)
        ix = np.floor((xy_arr[:, 0] - self.x0) / self.res).astype(np.int64)
        iy = np.floor((xy_arr[:, 1] - self.y0) / self.res).astype(np.int64)
        np.clip(ix, 0, self.nx - 1, out=ix)
        np.clip(iy, 0, self.ny - 1, out=iy)
        flat = iy * np.int64(self.nx) + ix
        return ix, iy, flat

    def rasterize(self, values: np.ndarray, flat: np.ndarray, how: str) -> np.ndarray:
        """Aggregate per-point values into a ``(ny, nx)`` float32 raster.

        Args:
            values: Per-point values of shape ``(N,)``. NaN entries are ignored.
            flat: Flat cell indices of shape ``(N,)`` (int64) from ``point_cells``.
            how: Aggregation mode: one of ``"max"``, ``"min"``, ``"mean"``, ``"sum"``, ``"count"``.

        Returns:
            Float32 raster of shape ``(ny, nx)``. Empty cells are NaN for
            ``max``/``min``/``mean`` and ``0.0`` for ``sum``/``count``.
        """
        if how not in ("max", "min", "mean", "sum", "count"):
            raise ValueError(f"Unsupported rasterize mode: {how!r}")

        vals = np.asarray(values, dtype=np.float64)
        flat_arr = np.asarray(flat, dtype=np.int64)
        if vals.shape != flat_arr.shape:
            raise ValueError(f"values shape {vals.shape} != flat shape {flat_arr.shape}")

        valid = ~np.isnan(vals)
        v_vals = vals[valid]
        v_flat = flat_arr[valid]
        n_cells = self.nx * self.ny

        if how == "count":
            out = np.bincount(v_flat, minlength=n_cells).astype(np.float32)
        elif how == "sum":
            out = np.bincount(v_flat, weights=v_vals, minlength=n_cells).astype(np.float32)
        elif how == "mean":
            cnt = np.bincount(v_flat, minlength=n_cells)
            total = np.bincount(v_flat, weights=v_vals, minlength=n_cells)
            out = np.full(n_cells, np.nan, dtype=np.float32)
            nz = cnt > 0
            out[nz] = (total[nz] / cnt[nz]).astype(np.float32)
        elif how == "max":
            out = np.full(n_cells, -np.inf, dtype=np.float32)
            if v_flat.size > 0:
                np.maximum.at(out, v_flat, v_vals.astype(np.float32))
            out[np.isneginf(out)] = np.nan
        else:  # how == "min"
            out = np.full(n_cells, np.inf, dtype=np.float32)
            if v_flat.size > 0:
                np.minimum.at(out, v_flat, v_vals.astype(np.float32))
            out[np.isposinf(out)] = np.nan

        return out.reshape((self.ny, self.nx))

    def sample(self, raster: np.ndarray, flat: np.ndarray) -> np.ndarray:
        """Sample raster values at per-point flat cell indices (nearest cell).

        Args:
            raster: 2D array of shape ``(ny, nx)``.
            flat: Flat cell indices of shape ``(N,)`` (int64).

        Returns:
            1D array of shape ``(N,)`` with the same dtype as ``raster``.
        """
        arr = np.asarray(raster)
        if arr.shape != self.shape:
            raise ValueError(f"Expected raster shape {self.shape}, got {arr.shape}")
        return arr.ravel()[np.asarray(flat, dtype=np.int64)]

    def sample_bilinear(self, raster: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Bilinearly sample a NaN-free raster at 2D point coordinates.

        Args:
            raster: 2D array of shape ``(ny, nx)`` containing no NaN values.
            xy: Array of shape ``(N, 2)`` in metres (float64).

        Returns:
            Float32 array of shape ``(N,)`` interpolated at ``xy``.
        """
        arr = np.asarray(raster, dtype=np.float32)
        if arr.shape != self.shape:
            raise ValueError(f"Expected raster shape {self.shape}, got {arr.shape}")
        if np.isnan(arr).any():
            raise ValueError("sample_bilinear requires a raster with no NaN values")

        xy_arr = np.asarray(xy, dtype=np.float64)
        rows = (xy_arr[:, 1] - self.y0) / self.res - 0.5
        cols = (xy_arr[:, 0] - self.x0) / self.res - 0.5
        return map_coordinates(arr, [rows, cols], order=1, mode="nearest").astype(np.float32)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cell-centre coordinate grids in metres.

        Returns:
            Tuple ``(X, Y)`` of two float64 arrays of shape ``(ny, nx)`` in metres,
            with row 0 at the south edge and column 0 at the west edge.
        """
        xs = self.x0 + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.res
        ys = self.y0 + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.res
        x_grid, y_grid = np.meshgrid(xs, ys)
        return x_grid, y_grid
