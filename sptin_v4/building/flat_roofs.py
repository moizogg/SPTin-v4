"""Flat roofs and terraces in drone data that would come out as vegetation.

A terrace full of railings, furniture and planters looks rough on a 0.5 m grid, so the crown check at the end
took it for a tree crown although the building step had it right; a small terrace next to the main roof can
also be refused as a building of its own. What gives both away is the floor: points that lie flat, smooth and
level over several square metres and are not green. Tree crowns have no such floor.

  claim_flat_parts   undecided flat floors, high enough and touching a house, become building
  keep_flat_roofs    building points on (or right beside, not higher than a parapet) a flat floor stay
                     building when the crown check wants to turn them into vegetation
  claim_house_rim    grey points right beside a house (balconies, awnings, railings, walls) become building,
                     only in files where trees are known to look green
Green points are never touched by any of them.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _flat_floors(ctx: PipelineContext, pts: np.ndarray, green: np.ndarray, min_hag: float):
    """Flat floors among ``pts`` (bool): label raster (0 = none), number, floor height per label (absolute z)."""
    F = C.FLAT_ROOFS
    f, shape = ctx.feats, ctx.grid.shape
    n_cells = shape[0] * shape[1]
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    flat = np.flatnonzero(pts & ~green & (hag >= min_hag) & (np.nan_to_num(f["rough"], nan=9.0) <= F["max_rough"])
                          & (np.abs(np.nan_to_num(f["nz"])) >= F["min_nz"]))
    if flat.size == 0:
        return np.zeros(shape, np.int32), 0, np.zeros(1)
    c = ctx.cell[flat]
    cnt = np.bincount(c, minlength=n_cells)
    of = np.bincount(ctx.cell[pts & (hag >= min_hag)], minlength=n_cells)
    occ = ((cnt >= F["cell_min_pts"]) & (cnt >= F["cell_min_share"] * of)).reshape(shape)
    occ = ndimage.binary_opening(occ, structure=np.ones((2, 2), bool))
    comp, n = ndimage.label(occ, structure=np.ones((3, 3), int))
    if n == 0:
        return comp, 0, np.zeros(1)
    z = ctx.xyz[flat, 2]
    lab = comp.ravel()[c]
    ids = np.arange(1, n + 1)
    lo = ndimage.labeled_comprehension(z, lab, ids, lambda v: np.percentile(v, 10), float, 0.0)
    hi = ndimage.labeled_comprehension(z, lab, ids, lambda v: np.percentile(v, 90), float, 0.0)
    mid = ndimage.labeled_comprehension(z, lab, ids, np.median, float, 0.0)
    area = np.bincount(comp.ravel(), minlength=n + 1)[1:] * ctx.grid.res ** 2
    ok = np.r_[False, (area >= F["min_m2"]) & (hi - lo <= F["max_level_m"])]
    new = np.where(ok, np.cumsum(ok), 0)
    return new[comp].astype(np.int32), int(ok.sum()), np.r_[0.0, mid[ok[1:]]]


def claim_flat_parts(ctx: PipelineContext) -> None:
    from sptin_v4.vegetation.veg_engine import is_green
    F = C.FLAT_ROOFS
    rep = {"claimed_patches": 0, "claimed_points": 0}
    ctx.reports["flat_roofs"] = rep
    if not F["enabled"] or ctx.modality != "uav_photogrammetry":
        return
    und = (ctx.labels == C.CLS_UNDECIDED) & ~ctx.is_ground
    green = is_green(ctx)
    comp, n, zf = _flat_floors(ctx, und, green, F["claim_min_hag_m"])
    if n == 0:
        return
    shape, n_cells = ctx.grid.shape, comp.size
    house = (np.bincount(ctx.cell[ctx.labels == C.CLS_BUILDING], minlength=n_cells) > 0).reshape(shape)
    near = ndimage.binary_dilation(house, structure=np.ones((3, 3), bool),
                                   iterations=max(1, int(round(F["touch_m"] / ctx.grid.res))))
    touch = np.zeros(n + 1, bool)
    touch[np.unique(comp[near])] = True
    touch[0] = False
    # the gaps between floor cells are furniture, planters, skylights: closed, never grown outward
    r = max(1, int(round(F["gap_m"] / 2 / ctx.grid.res)))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    inside = ndimage.binary_closing(np.pad(touch[comp], r), structure=disk)[r:-r, r:-r]
    iy, ix = ndimage.distance_transform_edt(~touch[comp], return_distances=False, return_indices=True)
    lab = np.where(inside, comp[iy, ix], 0).ravel()[ctx.cell]
    dz = ctx.xyz[:, 2] - zf[lab]
    take = und & ~green & (lab > 0) & (dz >= -F["max_level_m"]) & (dz <= F["parapet_m"])
    ctx.labels[take] = C.CLS_BUILDING
    rep.update(claimed_patches=int(touch.sum()), claimed_points=int(take.sum()))
    logger.info("Flat roofs: %s", rep)


def keep_flat_roofs(ctx: PipelineContext, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """``before`` / ``after`` = classes around the crown check; returns ``after`` with flat roofs put back."""
    from sptin_v4.vegetation.veg_engine import is_green
    F = C.FLAT_ROOFS
    rep = ctx.reports.setdefault("flat_roofs", {})
    rep.update(kept_patches=0, kept_points=0)
    flipped = (before == C.CLS_BUILDING) & (after != before)
    if not F["enabled"] or ctx.modality != "uav_photogrammetry" or not flipped.any():
        return after
    green = is_green(ctx)
    comp, n, zf = _flat_floors(ctx, flipped, green, F["keep_min_hag_m"])
    if n == 0:
        return after
    # railings, parapets and the facade under them: everything flipped close to the floor, up to parapet height
    d, (iy, ix) = ndimage.distance_transform_edt(comp == 0, return_indices=True)
    near = np.where(d * ctx.grid.res <= F["beside_m"], comp[iy, ix], 0).ravel()[ctx.cell]
    back = flipped & ~green & (near > 0) & (ctx.xyz[:, 2] <= zf[near] + F["parapet_m"])
    out = after.copy()
    out[back] = before[back]
    rep.update(kept_patches=n, kept_points=int(back.sum()))
    logger.info("Flat roofs: %s", rep)
    return out


def claim_house_rim(ctx: PipelineContext, cls: np.ndarray) -> np.ndarray:
    """Vegetation / unclassified points beside a house that are not green -> building.

    Only where this file itself shows that colour tells trees apart: SPT is reliable on trees (SPT_TRUST) and
    nearly all vegetation well away from houses is green (Swiss piece 93%, but only a third beside houses)."""
    from sptin_v4.vegetation.veg_engine import is_green, spt_tree_trust
    F = C.FLAT_ROOFS
    rep = ctx.reports.setdefault("flat_roofs", {})
    rep.update(rim_points=0, green_share_of_trees=None)
    spt_tree_trust(ctx)
    if not F["enabled"] or not F["rim_enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None \
            or not ctx.reports["spt_tree_trust"]["trusted"]:
        return cls
    shape, res = ctx.grid.shape, ctx.grid.res
    n_cells = shape[0] * shape[1]
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    green = is_green(ctx)
    # houses: solid pieces of building, thin or scattered bits do not count
    house = (np.bincount(ctx.cell[cls == C.CLS_BUILDING], minlength=n_cells) > 0).reshape(shape)
    house = ndimage.binary_closing(np.pad(house, 2), structure=np.ones((3, 3), bool), iterations=2)[2:-2, 2:-2]  # thin data has gaps
    k = max(1, int(round(F["rim_house_open_m"] / 2 / res)))
    house = ndimage.binary_opening(house, structure=np.ones((2 * k + 1,) * 2, bool))
    comp, n = ndimage.label(house, structure=np.ones((3, 3), int))
    if n == 0:
        return cls
    big = np.bincount(comp.ravel(), minlength=n + 1) * res * res >= F["rim_house_min_m2"]
    big[0] = False
    house = big[comp]
    if not house.any():
        return cls
    d, (iy, ix) = ndimage.distance_transform_edt(~house, return_indices=True)
    d = (d * res).ravel()[ctx.cell]
    veg = np.isin(cls, (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG))
    away = veg & (d > F["rim_away_m"]) & (hag >= F["rim_min_hag_m"])
    if away.sum() < C.SPT_TRUST["min_points"]:
        return cls
    share = float(green[away].mean())
    rep["green_share_of_trees"] = round(share, 3)
    if share < F["rim_min_green_trees"]:
        return cls
    top = np.full(n_cells, -np.inf)
    b = cls == C.CLS_BUILDING
    np.maximum.at(top, ctx.cell[b], ctx.xyz[b, 2])
    roof = top.reshape(shape)[iy, ix].ravel()[ctx.cell]
    # a cell joins when it is mostly not green: single grey leaves inside a crown stay with the crown
    up = (veg | (cls == C.CLS_UNCLASSIFIED)) & (hag >= F["rim_min_hag_m"])
    w = max(3, int(round(F["rim_smooth_m"] / res)) | 1)
    tot = ndimage.uniform_filter(np.bincount(ctx.cell[up], minlength=n_cells).reshape(shape).astype(float), w)
    gre = ndimage.uniform_filter(np.bincount(ctx.cell[up & green], minlength=n_cells).reshape(shape).astype(float), w)
    grey = (tot > 0) & (gre <= F["rim_max_green"] * tot)
    # a balcony ends near the house; grey growth that goes on farther out is a brown or bare tree: stay clear of it
    has = np.bincount(ctx.cell[up & ~green], minlength=n_cells).reshape(shape) > 0
    has = ndimage.binary_closing(np.pad(has, 2), structure=np.ones((3, 3), bool))[2:-2, 2:-2]
    beyond = has & grey & (ndimage.distance_transform_edt(~house) * res > F["rim_m"])
    beyond = ndimage.binary_opening(beyond, structure=np.ones((3, 3), bool))
    bl, nb = ndimage.label(beyond, structure=np.ones((3, 3), int))
    tree = np.bincount(bl.ravel(), minlength=nb + 1) * res * res >= F["rim_tree_m2"]
    tree[0] = False
    if tree.any():
        grey &= ndimage.distance_transform_edt(~tree[bl]) * res > F["rim_m"] + 0.5
    grey = grey.ravel()[ctx.cell]
    take = up & (d <= F["rim_m"]) & ~green & grey & (ctx.xyz[:, 2] <= roof + F["parapet_m"])
    out = cls.copy()
    out[take] = C.CLS_BUILDING
    rep["rim_points"] = int(take.sum())
    logger.info("Flat roofs: %s", rep)
    return out
