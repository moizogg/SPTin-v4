"""Phase 5: turn accepted building objects into exact building POINTS.

Phase 4 decides which objects are buildings on a grid (0.25-0.6 m cells). Here every point in and around
each accepted building is judged against a reconstructed roof surface:

    on the roof surface (incl. eaves just outside)       -> building
    above the roof, part of a blob that reaches a tree    -> NOT building (overhanging branch)
      outside the roof, or looks like vegetation
    above the roof, contained in the roof, not vegetal    -> building (water tank, stair room, panels, AC)
    below the roof edge, on the wall corridor             -> building (facade; LiDAR)
    drone data: the sloped "skin" just outside the edge   -> building, down to a ground-flare floor
    anything else (ground, bushes / cars against walls)   -> not building (left to later phases)

Design notes (from review + measurements):
* The roof surface is built from the LOWER layer (last/single returns on multi-return LiDAR), median per cell,
  then smoothed, so overhanging branches do not become "the roof".
* "On the roof" tolerance comes from THIS file's roof noise: max(ROOF_TOL_MIN_M, k x sigma_roof), sigma_roof =
  1.4826 x MAD of last-return roof points around the surface in roof interiors.
* Rooftop structure vs branch is decided by connectivity, not height: a branch blob extends past the roof
  outline into tree canopy; a tank / stair room sits inside the roof.
* Walls attach only in a corridor just inside the roof edge (and 0.2 m outside); walls that continue past the
  roof are fences / garden walls for Phase 7.
* Missing walls never count against a building (drone data).
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _cells(m: float, res: float) -> int:
    return max(1, int(round(m / res)))


def _fill_small_holes(mask: np.ndarray, max_cells: int) -> np.ndarray:
    """Fill holes (skylights, scan gaps) but not courtyards."""
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lab, n = ndimage.label(holes)
    if n == 0:
        return mask.copy()
    size = np.bincount(lab.ravel(), minlength=n + 1)
    small = size <= max_cells
    small[0] = False
    return mask | small[lab]


def refine_building_points(ctx: PipelineContext) -> None:
    """Label building points (class 6) around accepted candidates; fills ``rasters["bldg_final"]``."""
    P = C.PHASE5
    res = ctx.grid.res
    shape = ctx.grid.shape
    B = ctx.rasters.get("bldg_accepted")
    if getattr(ctx, "labels", None) is None:
        ctx.labels = np.zeros(ctx.n, np.uint8)
    if B is None or not np.any(B > 0):
        ctx.rasters["bldg_final"] = np.zeros(shape, np.uint8)
        ctx.reports["n_building_points"] = 0
        return

    mask = B > 0
    foot = _fill_small_holes(mask, int(P["hole_max_m2"] / (res * res)))
    # building id per cell (holes take the id of the surrounding building)
    _, (hi, hj) = ndimage.distance_transform_edt(~mask, return_indices=True)
    bid = np.where(foot, B[hi, hj], 0)

    d_out = ndimage.distance_transform_edt(~foot) * res          # metres outside the footprint
    d_in = ndimage.distance_transform_edt(foot) * res            # metres inside the footprint
    zone = foot | (d_out <= P["zone_out_m"])

    cell = ctx.cell
    hag = ctx.hag
    z = ctx.xyz[:, 2]
    nong = ~ctx.is_ground
    in_zone = zone.ravel()[cell] & nong & (hag >= P["min_hag_m"])
    idx = np.flatnonzero(in_zone)
    if idx.size == 0:
        ctx.rasters["bldg_final"] = np.zeros(shape, np.uint8)
        ctx.reports["n_building_points"] = 0
        return
    c = cell[idx]
    zz = z[idx]
    infp = foot.ravel()[c]

    # ---------------------------------------------------------------- roof surface (lower layer)
    rn, nr = getattr(ctx, "return_number", None), getattr(ctx, "number_of_returns", None)
    multi = rn is not None and nr is not None and float(np.mean(np.asarray(nr) > 1)) > C.MULTI_RETURN_MIN_SHARE
    last = (np.asarray(rn)[idx] == np.asarray(nr)[idx]) if multi else np.ones(idx.size, bool)
    src = infp & last & (hag[idx] >= P["roof_min_hag_m"])
    ncell = shape[0] * shape[1]
    surf = np.full(ncell, np.nan)
    if np.any(src):
        order = np.lexsort((zz[src], c[src]))
        cs, zs = c[src][order], zz[src][order]
        st = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
        cnt = np.diff(np.r_[st, cs.size])
        # per-cell upper quartile of the lower layer: a median is pulled down where a cell holds both the
        # roof edge and wall points (walls are last returns too), making the real edge look "above the roof"
        q = np.minimum((cnt * P["roof_cell_quantile"]).astype(np.int64), cnt - 1)
        surf[cs[st]] = zs[st + q]
    surf = surf.reshape(shape)
    have = np.isfinite(surf) & foot
    if not np.any(have):
        ctx.rasters["bldg_final"] = np.zeros(shape, np.uint8)
        ctx.reports["n_building_points"] = 0
        return
    _, (si, sj) = ndimage.distance_transform_edt(~have, return_indices=True)
    surf = surf[si, sj]                                           # every cell takes its nearest roof value
    k = _cells(P["roof_smooth_m"], res) | 1
    surf = ndimage.median_filter(surf, size=k)

    # ---------------------------------------------------------------- file's own roof noise -> tolerance
    interior = d_in >= P["noise_interior_m"]
    r_sel = src & interior.ravel()[c]
    if r_sel.sum() >= 50:
        r = zz[r_sel] - surf.ravel()[c[r_sel]]
        sigma = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    else:
        sigma = 0.05
    tol = max(P["roof_tol_min_m"], P["roof_tol_sigmas"] * sigma)

    dz = zz - surf.ravel()[c]
    dout = d_out.ravel()[c]
    din = d_in.ravel()[c]
    f = ctx.feats
    exg = np.nan_to_num(f["exg_rel"][idx], nan=0.0) if "exg_rel" in f else np.zeros(idx.size)
    rough = np.nan_to_num(f["rough"][idx], nan=0.0) if "rough" in f else np.zeros(idx.size)
    nz = np.abs(np.nan_to_num(f["nz"][idx], nan=0.0)) if "nz" in f else np.zeros(idx.size)
    mr = np.nan_to_num(f["multi_return"][idx], nan=0.0) if "multi_return" in f else np.zeros(idx.size)
    green = exg >= P["green_exg"]

    # ---------------------------------------------------------------- 1. roof surface (+ eaves)
    on_roof = (np.abs(dz) <= tol) & (infp | (dout <= P["eave_out_m"])) & ~(green & ~infp)

    # ---------------------------------------------------------------- 2. above the roof: branch or structure?
    above = infp & (dz > tol)
    keep_above = np.zeros(idx.size, bool)
    n_branch_pts = n_struct_pts = n_branch_blobs = n_struct_blobs = 0
    if np.any(above):
        acell = np.zeros(ncell, bool)
        acell[c[above]] = True
        alab, na = ndimage.label(acell.reshape(shape), structure=np.ones((3, 3)))
        # tree canopy outside the roofs: raised, not building, near roof height or above
        ndsm = ctx.rasters["ndsm"]
        # canopy = raised, beyond the eaves, and vegetation-like (green or rough) -- the building's own eaves
        # and neighbouring roofs are not canopy
        veg_cell = np.zeros(shape, bool)
        if "exg_rel" in ctx.rasters:
            veg_cell |= np.nan_to_num(ctx.rasters["exg_rel"], nan=0.0) >= P["branch_exg"]
        if "rough" in ctx.rasters:
            veg_cell |= np.nan_to_num(ctx.rasters["rough"], nan=0.0) >= P["branch_rough"]
        canopy = (~foot) & (d_out > P["eave_out_m"]) & (ndsm >= P["canopy_min_hag_m"]) & veg_cell
        reach = ndimage.binary_dilation(canopy, iterations=_cells(P["branch_reach_m"], res))
        comp_pt = alab.ravel()[c]
        sel = above & (comp_pt > 0)
        ids = comp_pt[sel]
        n_c = na + 1
        cnt_c = np.maximum(np.bincount(ids, minlength=n_c), 1)
        # how far the blob rises above the roof: ridges / edges rise 0.2-0.5 m, branches usually > 0.8 m
        rise = np.zeros(n_c)
        np.maximum.at(rise, ids, dz[sel])
        rough_c = (np.bincount(ids, weights=(rough[sel] >= P["branch_rough"]).astype(float), minlength=n_c) / cnt_c
                   >= P["branch_vote_share"]) & (rise >= P["branch_min_rise_m"])
        veg_c = (np.bincount(ids, weights=(exg[sel] >= P["branch_exg"]).astype(float), minlength=n_c) / cnt_c
                 >= P["branch_vote_share"]) \
            | rough_c \
            | (np.bincount(ids, weights=(mr[sel] >= 0.5).astype(float), minlength=n_c) / cnt_c
               >= P["branch_vote_share"])
        touches = np.zeros(n_c, bool)
        tcells = np.unique(alab[reach & (alab > 0)])
        touches[tcells] = True
        branch_c = veg_c & touches | (np.bincount(ids, weights=green[sel].astype(float), minlength=n_c) / cnt_c
                                      >= P["branch_green_share"])
        # air gap below: a tank / stair room stands ON the roof; a blob whose lowest point floats well above
        # the roof (branch tips, wires, birds) is not part of the building
        base = np.full(n_c, np.inf)
        np.minimum.at(base, ids, dz[sel])
        floating = base > tol + P["float_gap_m"]
        branch_c = branch_c | floating
        branch_c[0] = False
        keep_above[np.flatnonzero(sel)] = ~branch_c[ids]
        n_branch_blobs, n_struct_blobs = int(branch_c[1:].sum()), int((~branch_c[1:]).sum())
        n_branch_pts = int((sel & branch_c[comp_pt]).sum())
        n_struct_pts = int((sel & ~branch_c[comp_pt]).sum())

    # ---------------------------------------------------------------- 3. walls under the roof edge
    wall_corr = (infp & (din <= P["wall_in_m"])) | (~infp & (dout <= P["wall_out_m"]))
    wall = (dz < -tol) & wall_corr & ~green & (hag[idx] >= P["wall_min_hag_m"]) & (nz <= P["wall_max_nz"])
    # deeper under a roof (carport, under-eave) inside the footprint
    under = (dz < -tol) & infp & (din > P["wall_in_m"]) & ~green & (hag[idx] >= P["wall_min_hag_m"])

    # ---------------------------------------------------------------- 4. drone "skin" walls
    # facades seen from the side also lie far below the top surface, so drone data with good walls fails the
    # see-through test and lost exactly those walls: drone data without echoes always counts as solid here
    drone = P["skin_all_drone"] and ctx.modality == "uav_photogrammetry"
    solid = (ctx.reports.get("see_through_frac", 1.0) < C.SEE_THROUGH_MIN or drone) and not multi
    skin = np.zeros(idx.size, bool)
    if solid:
        skin = (~infp) & (dout <= P["skin_out_m"]) & (dz < -tol) & ~green & (hag[idx] >= P["skin_min_hag_m"])
        # a tree against the wall stays a tree where SPT has proven reliable on trees in this file
        from sptin_v4.vegetation.veg_engine import spt_tree_trust
        spt_tree_trust(ctx)
        if ctx.reports["spt_tree_trust"]["trusted"]:
            skin &= ~(np.asarray(ctx.probs["dales_veg"])[idx] > np.asarray(ctx.probs["dales_building"])[idx])

    is_b = on_roof | (above & keep_above) | wall | under | skin
    if C.PHASE5.get("debug", False):     # per-point reason, for pictures
        code = np.zeros(idx.size, np.uint8)
        code[under] = 5
        code[skin] = 6
        code[wall] = 4
        code[above & ~keep_above] = 3
        code[above & keep_above] = 2
        code[on_roof] = 1
        ctx.p5_debug = (idx, code)
    b_idx = idx[is_b]
    ctx.labels[b_idx] = C.CLS_BUILDING
    cnt = np.bincount(ctx.cell[b_idx], minlength=ncell).reshape(shape)
    ctx.rasters["bldg_final"] = (cnt > 0).astype(np.uint8)
    ctx.rasters["roof_surface"] = surf.astype(np.float32)
    ctx.reports["n_building_points"] = int(b_idx.size)
    ctx.reports["phase5"] = {
        "roof_sigma_m": round(sigma, 4), "roof_tol_m": round(tol, 3), "multi_return_surface": bool(multi),
        "solid_surface_skins": bool(solid),
        "roof": int(on_roof.sum()), "rooftop_structures": n_struct_pts, "overhang_removed": n_branch_pts,
        "struct_blobs": n_struct_blobs, "branch_blobs": n_branch_blobs,
        "walls": int((wall & ~on_roof).sum()), "under_roof": int((under & ~wall & ~on_roof).sum()),
        "skin": int((skin & ~on_roof).sum()),
    }
    logger.info("Phase 5 building points: %d %s", b_idx.size, ctx.reports["phase5"])
