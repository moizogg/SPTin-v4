# sptin_v4/context.py
"""Shared PipelineContext container passed between all SPTinVisualizer V4.0 phases."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pyproj import CRS
    from sptin_v4.grid import Grid


@dataclass
class PipelineContext:
    """Shared state container carrying all per-point arrays, rasters, and metadata.

    All per-point arrays have length ``n`` (the original point count) in the exact
    input file order. Coordinates ``xyz`` and ``offset`` are in metres (float64).
    """

    in_path: str
    stem: str
    out_dir: str
    n: int
    xyz: np.ndarray
    offset: np.ndarray
    orig_class: np.ndarray
    crs: CRS | None = None
    modality: str = ""
    xy_unit_factor: float = 1.0
    z_unit_factor: float = 1.0
    rgb: np.ndarray | None = None
    nir: np.ndarray | None = None
    intensity: np.ndarray | None = None
    return_number: np.ndarray | None = None
    number_of_returns: np.ndarray | None = None
    is_ground: np.ndarray | None = None
    hag: np.ndarray | None = None
    feats: dict[str, np.ndarray] = field(default_factory=dict)
    grid: Grid | None = None
    cell: np.ndarray | None = None
    rasters: dict[str, np.ndarray] = field(default_factory=dict)
    probs: dict[str, np.ndarray] = field(default_factory=dict)
    labels: np.ndarray | None = None
    judge: dict[str, Any] | None = None
    reports: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
