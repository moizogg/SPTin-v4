"""Is this an aerial point cloud? (airborne LiDAR / drone mapping, viewed from above)

The classifier assumes a top-down view: per spot one top surface (roof, canopy, ground) with at most a
few layers below it. Handheld / terrestrial / indoor scans break that: they are far denser and see
floors, balconies, ceilings and facades stacked at the same spot from below. Measured, not trusted from
the file header:

* occupied density: points per occupied 1 m cell. Aerial ~5-500; the handheld test scan ~8,000.
* stacked layers: share of occupied 1 m cells whose points form >= 3 height layers separated by
  >= 1.5 m gaps (aerial: ground + canopy rarely 3+ in most cells; handheld courtyard: floors + balconies).
"""

from __future__ import annotations

import logging

import numpy as np

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")


class GroundBasedScanError(RuntimeError):
    pass


def check_aerial(xyz: np.ndarray, sample: int = 2_000_000, seed: int = 0) -> dict:
    n = len(xyz)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, sample, replace=False) if n > sample else np.arange(n)
    p = xyz[idx]
    ix = np.floor(p[:, 0] - p[:, 0].min()).astype(np.int64)
    iy = np.floor(p[:, 1] - p[:, 1].min()).astype(np.int64)
    key = iy * (int(ix.max()) + 1) + ix
    occupied = np.unique(key).size
    density = n / max(occupied, 1)                     # points per occupied m2 (full point count)

    order = np.lexsort((p[:, 2], key))
    ks, zs = key[order], p[order, 2]
    gap = (np.diff(zs) >= C.AERIAL_CHECK["layer_gap_m"]) & (ks[1:] == ks[:-1])
    layers = np.bincount(np.searchsorted(np.unique(ks), ks[1:][gap]), minlength=occupied) + 1
    multi = float(np.mean(layers >= 3))

    A = C.AERIAL_CHECK
    ground_based = density > A["max_density"] or (density > A["layer_min_density"] and multi > A["max_multilayer_share"])
    rep = {"occupied_density_pts_m2": round(float(density), 1), "multilayer_share": round(multi, 3),
           "ground_based_scan": bool(ground_based)}
    return rep


def enforce_aerial(ctx) -> None:
    rep = check_aerial(ctx.xyz)
    ctx.reports["aerial_check"] = rep
    if rep["ground_based_scan"]:
        msg = (f"This looks like a handheld / terrestrial / indoor scan, not aerial data "
               f"(density {rep['occupied_density_pts_m2']:.0f} pts per occupied m2, "
               f"{rep['multilayer_share']:.0%} of cells with 3+ stacked layers). SPTin classifies aerial "
               f"LiDAR and drone mapping (top-down view); results on ground-based scans are not meaningful.")
        if C.ALLOW_GROUND_BASED:
            logger.warning(msg + " Continuing because ALLOW_GROUND_BASED = True.")
        else:
            raise GroundBasedScanError(msg)
    else:
        logger.info("Aerial check: %s", rep)
