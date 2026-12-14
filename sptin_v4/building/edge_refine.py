"""Turn accepted building objects into exact building points (roofs, eaves, facades, parapets).

Branches above the roof and bushes against walls are left undecided for the vegetation engine.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _green(ctx: PipelineContext, idx: np.ndarray, ndvi_thr: float, exg_thr: float) -> np.ndarray:
    f = ctx.feats
    if "ndvi" in f:
        return np.nan_to_num(f["ndvi"][idx], nan=-1.0) > ndvi_thr
    if "exg_rel" in f:
        return np.nan_to_num(f["exg_rel"][idx], nan=-1e9) > exg_thr
    return np.zeros(idx.size, dtype=bool)


def refine_building_points(ctx: PipelineContext) -> None:
    """Label building points (class 6) around accepted candidates; fills ``rasters["bldg_final"]``."""
    B = ctx.rasters["bldg_accepted"]
    res = ctx.grid.res
    mod = ctx.modality
    mask = B > 0
    if not mask.any():
        ctx.rasters["bldg_final"] = np.zeros(ctx.grid.shape, np.uint8)
        ctx.reports["n_building_points"] = 0
        return

    dsm = ctx.rasters["dsm"]
    filled = ndimage.binary_fill_holes(mask)
    # roof surface: only roof cells feed the 3x3 median (non-roof cells take their nearest roof value)
    dist, (ri, ci) = ndimage.distance_transform_edt(~mask, return_distances=True, return_indices=True)
    roof = ndimage.median_filter(dsm[ri, ci], size=3)
    dist_out = dist * res
    ring = (~filled) & (dist_out <= C.EDGE_RING_M)
    zone = filled | ring

    sel = (~ctx.is_ground) & (ctx.hag >= C.MIN_POINT_HAG_FOR_BUILDING) & zone.ravel()[ctx.cell]
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        ctx.rasters["bldg_final"] = np.zeros(ctx.grid.shape, np.uint8)
        ctx.reports["n_building_points"] = 0
        return
    cell = ctx.cell[idx]
    z = ctx.xyz[idx, 2]
    dz = z - roof.ravel()[cell]
    tol = C.ROOF_TOL_M[mod]
    inside = filled.ravel()[cell]
    hole = inside & ~mask.ravel()[cell]
    in_ring = ring.ravel()[cell]
    d_out = dist_out.ravel()[cell]
    rough = np.nan_to_num(ctx.feats["rough"][idx], nan=np.inf)
    nz = np.nan_to_num(ctx.feats["nz"][idx], nan=1.0)
    smooth_thr = C.CAND_SMOOTH_MAX_ROUGH[mod]
    green = _green(ctx, idx, C.PARAPET_MAX_NDVI, C.PARAPET_MAX_EXG_REL)
    mr = ctx.feats.get("multi_return")
    porous = (np.nan_to_num(mr[idx], nan=0.0) > C.HEDGE_MIN_MULTI_RETURN) if (mr is not None and mod == "airborne_lidar") \
        else np.zeros(idx.size, bool)

    roof_r = inside & (np.abs(dz) <= tol) & ~(hole & green)
    under = inside & (dz < -tol) & (nz <= C.FACADE_MAX_NZ)
    edge_zone = inside | (in_ring & (d_out <= C.PARAPET_EDGE_M))
    above = edge_zone & (dz > tol) & (dz <= C.PARAPET_MAX_ABOVE_M) & ~green & ~porous
    din_pt = ndimage.distance_transform_edt(mask).ravel()[cell] * res
    near_edge = (din_pt <= C.PARAPET_EDGE_M) | in_ring
    rooftop = above & np.where(near_edge, rough <= 2.0 * smooth_thr, rough <= smooth_thr)
    eaves = in_ring & (np.abs(dz) <= tol) & ~green & ~porous
    facade = in_ring & (d_out <= C.FACADE_RING_M) & (nz <= C.FACADE_MAX_NZ) & (dz < tol) & ~green

    is_b = roof_r | under | rooftop | eaves | facade
    b_idx = idx[is_b]
    ctx.labels[b_idx] = C.CLS_BUILDING
    cnt = np.bincount(ctx.cell[b_idx], minlength=ctx.grid.nx * ctx.grid.ny).reshape(ctx.grid.shape)
    ctx.rasters["bldg_final"] = (cnt > 0).astype(np.uint8)
    ctx.reports["n_building_points"] = int(b_idx.size)
    ctx.reports["building_rule_counts"] = {
        "roof": int(roof_r.sum()), "under_roof": int((under & ~roof_r).sum()),
        "rooftop_parapet": int((rooftop & ~roof_r).sum()), "eaves": int((eaves & ~roof_r).sum()),
        "facade": int((facade & ~roof_r & ~under).sum()),
    }
    logger.info("Building points: %d %s", b_idx.size, ctx.reports["building_rule_counts"])
