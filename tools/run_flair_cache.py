"""Run the V3.3 FLAIR-INC 2D expert once per file and cache per-point probabilities.

Runs in the MAIN Colab Python (needs torch, segmentation_models_pytorch, laspy, huggingface_hub).
Writes ``<cache_dir>/<stem>_flair_probs_f16.npy`` with shape (N, 2): [p_building, p_vegetation],
in the input file's point order.

Usage:
    python -m tools.run_flair_cache <input.las|laz> [cache_dir]
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

TILE_M = 300.0
HALO_M = 32.0


HIDDEN_M = 1.5   # points this far below the top surface of their 0.2 m pixel are hidden from the camera


def main(in_path: str, cache_dir: str | None = None) -> str:
    import laspy

    from sptinvisualizer.fusion.universal_evidence import CH_BUILDING, CH_VEGETATION
    from sptinvisualizer.models.flair_2d_expert import Flair2DConfig, Flair2DExpert

    t0 = time.time()
    if cache_dir is None:   # the configured cache (SPTIN_CACHE), not Drive by default
        from sptin_v4 import config as C
        cache_dir = C.EXPERT_CACHE_DIRS[0]
    stem = Path(in_path).stem
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, f"{stem}_flair_probs_f16.npy")
    if os.path.exists(out_path):
        print(f"[FLAIR] already cached: {out_path}")
        return out_path

    las = laspy.read(in_path)
    dims = set(las.point_format.dimension_names)
    if not {"red", "green", "blue"} <= dims:
        raise SystemExit("[FLAIR] file has no RGB; FLAIR cannot run (the pipeline will simply skip this voter)")
    xy_f = 1.0
    try:
        from sptin_v4.io_las import unit_factors
        xy_f, _ = unit_factors(las.header.parse_crs())
    except Exception as exc:  # noqa: BLE001
        print(f"[FLAIR] could not read CRS units ({exc}); assuming metres")
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)
    xyz[:, :2] *= xy_f
    rgb = np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)]).astype(np.float32)
    if rgb.max() > 255:
        rgb /= 257.0
    rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    n = xyz.shape[0]
    del las

    expert = Flair2DExpert(Flair2DConfig())
    expert.load()
    print(f"[FLAIR] model on {expert._device}; {n:,} points")

    out = np.zeros((n, 2), dtype=np.float16)
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    nx = int(np.ceil((xyz[:, 0].max() - x0) / TILE_M)) or 1
    ny = int(np.ceil((xyz[:, 1].max() - y0) / TILE_M)) or 1
    tx = np.minimum(((xyz[:, 0] - x0) // TILE_M).astype(np.int64), nx - 1)
    ty = np.minimum(((xyz[:, 1] - y0) // TILE_M).astype(np.int64), ny - 1)
    for j in range(ny):
        for i in range(nx):
            core = np.flatnonzero((tx == i) & (ty == j))
            if core.size == 0:
                continue
            bx0, by0 = x0 + i * TILE_M - HALO_M, y0 + j * TILE_M - HALO_M
            bx1, by1 = bx0 + TILE_M + 2 * HALO_M, by0 + TILE_M + 2 * HALO_M
            halo = np.flatnonzero((xyz[:, 0] >= bx0) & (xyz[:, 0] < bx1) & (xyz[:, 1] >= by0) & (xyz[:, 1] < by1))
            res = expert.predict_tile(xyz[halo], rgb_u8[halo])
            pos = np.searchsorted(halo, core)
            sc = res.class_scores[pos]
            out[core, 0] = sc[:, CH_BUILDING].astype(np.float16)
            out[core, 1] = sc[:, CH_VEGETATION].astype(np.float16)
            # points hidden under the visible surface (lidar ground and walls under a crown or eave) were
            # never seen by the camera: they abstain (0.5 = no vote) instead of inheriting the crown's class
            px = np.floor((xyz[core, :2] - (bx0, by0)) / 0.2).astype(np.int64)
            key = px[:, 0] * 1_000_003 + px[:, 1]
            uk, inv = np.unique(key, return_inverse=True)
            zt = np.full(len(uk), -np.inf)
            np.maximum.at(zt, inv, xyz[core, 2])
            hidden = xyz[core, 2] < zt[inv] - HIDDEN_M
            out[core[hidden]] = 0.5
            print(f"[FLAIR] tile {j * nx + i + 1}/{nx * ny}: {core.size:,} points ({time.time() - t0:.0f}s)", flush=True)
    tmp = out_path + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, out_path)
    print(f"[FLAIR] saved {out_path} in {time.time() - t0:.0f}s | mean building {float(out[:, 0].astype(np.float32).mean()):.3f} vegetation {float(out[:, 1].astype(np.float32).mean()):.3f}")
    return out_path


if __name__ == "__main__":
    main(*sys.argv[1:])
