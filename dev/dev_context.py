"""Offline development harness: build a PipelineContext from an uncompressed LAS without laspy/PDAL.

A simple morphological ground filter stands in for PDAL SMRF; it is ONLY for development tests.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import grey_opening, distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "dev")):
    if p not in sys.path:
        sys.path.insert(0, p)

from sptin_v4 import config as C  # noqa: E402
from sptin_v4.context import PipelineContext  # noqa: E402
from las_numpy import read_las_numpy  # noqa: E402


def simple_ground(xyz: np.ndarray, rn=None, nr=None, cell=1.0, window_m=21.0, tol=0.35) -> np.ndarray:
    """Dev-only stand-in for SMRF: grey opening of a 1 m min-z grid, points within tol are ground."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    last = np.ones(len(z), bool) if rn is None else (rn == nr)
    ix = np.floor((x - x.min()) / cell).astype(int)
    iy = np.floor((y - y.min()) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    zmin = np.full((ny, nx), np.inf)
    np.minimum.at(zmin, (iy[last], ix[last]), z[last])
    empty = ~np.isfinite(zmin)
    if empty.any():
        idx = distance_transform_edt(empty, return_distances=False, return_indices=True)
        zmin = zmin[tuple(idx)]
    w = int(window_m / cell) | 1
    opened = grey_opening(zmin, size=(w, w))
    # second, smaller opening keeps gentle terrain
    surf = np.minimum(opened + 0.0, zmin)
    return (z - surf[iy, ix]) < tol


def make_context(las_path: str, modality: str = "airborne_lidar", out_root: str = "/home/claude/dev_out") -> PipelineContext:
    d = read_las_numpy(las_path)
    xyz = d["xyz"]
    n = len(xyz)
    rgb = d.get("rgb")
    if rgb is not None:
        rgb = rgb.astype(np.float32)
        if rgb.max() > 255:
            rgb /= 257.0
    g = simple_ground(xyz, d["return_number"], d["number_of_returns"])
    orig = np.where(g, 2, 1).astype(np.uint8)  # injected as "provider ground"
    stem = Path(las_path).stem
    out_dir = os.path.join(out_root, stem)
    os.makedirs(out_dir, exist_ok=True)
    C.OUT_ROOT = out_root
    return PipelineContext(
        in_path=las_path, stem=stem, out_dir=out_dir, n=n, xyz=xyz, offset=xyz.min(axis=0),
        orig_class=orig, crs=None, modality=modality, rgb=rgb, nir=None,
        intensity=d["intensity"], return_number=d["return_number"],
        number_of_returns=d["number_of_returns"], labels=np.zeros(n, np.uint8),
        reports={"modality_raw": {"multi_return_available": True}},
    )
