"""Universal V2.14 GOAT Fence & Wall Engine.

Sensor-agnostic 2D Local Line-Ribbon detector for fences, compound walls,
mud walls, brick/concrete boundary walls, and wooden/metal fences -> ASPRS 20.

Physical Invariants enforced:
1. Open Sky Above: Masks out verified ASPRS 6 roofs (+0.90m margin) so building
   exterior facades are never misclassified as freestanding walls.
2. Cross-Class Candidate Pool: Scans Unclassified (1), Veg (3/4/5), and non-roof
   Building (6) so fences/walls missed by DALES or FLAIR are still recovered.
3. Local 2D XY Structure Tensor (0.25m cells, 2.25m radius): Finds thin vertical
   ribbons (linearity >= 0.86, half-width <= 0.62m, uniform top height) locally
   so touching trees or 90-deg L/T corners never destroy a long fence.
4. Foliage Shield: Blocks green trees and trimmed hedges via ExG, FLAIR veg,
   and volumetric scattering.
5. Vehicle / Pole Guard: Rejects wide flat-topped cars and narrow isolated poles.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, label as cc_label
from scipy.spatial import cKDTree

from .building_structure import BuildingStructureResult, COMP_ROOF


def detect_fences_and_walls(
    xyz: np.ndarray,
    hag: np.ndarray,
    cls: np.ndarray,
    ground_mask: np.ndarray,
    bldg_res: BuildingStructureResult,
    veg_s: np.ndarray,
    exg: np.ndarray | None = None,
    flair_veg: np.ndarray | None = None,
    cell_m: float = 0.25,
    window_r_m: float = 2.25,
) -> np.ndarray:
    """Return boolean mask of points verified as Fence / Compound & Mud Wall (ASPRS 20)."""
    n = xyz.shape[0]
    out_mask = np.zeros(n, dtype=bool)
    if n < 30:
        return out_mask

    pts = np.asarray(xyz, dtype=np.float64)
    hag_clean = np.nan_to_num(hag, nan=0.0)
    geom = bldg_res.geometry
    comp = bldg_res.component_type

    # 1. Open Sky Above: build verified-roof exclusion mask (+0.90m horizontal margin)
    # Must be horizontal/pitched (|n_z| >= 0.55) so crisp vertical brick walls at HAG>=2m are never treated as roofs!
    ver_roof = (
        (cls == 6)
        & (hag_clean >= 2.0)
        & (np.abs(geom.normals[:, 2]) >= 0.55)
        & (
            (comp == COMP_ROOF)
            | ((geom.scattering < 0.045) & (geom.normal_consistency >= 0.96))
            | ((geom.planarity > 0.62) & (geom.normal_consistency >= 0.94))
        )
    )

    # 2. Cross-class candidate pool (Unclassified + Veg + non-roof Building + existing Fence)
    cand = (
        (~ground_mask)
        & (comp != COMP_ROOF)
        & (hag_clean >= 0.25)
        & (hag_clean <= 3.80)
    )
    if exg is not None and exg.shape[0] == n:
        cand &= (exg < 0.055)
    if flair_veg is not None and flair_veg.shape[0] == n:
        cand &= (flair_veg < 0.42)
    # Block fluffy volumetric bushes/trees even when dry/dusty
    cand &= ~((geom.scattering >= 0.28) & (veg_s >= 0.72))

    c_idx = np.flatnonzero(cand)
    if c_idx.size < 30:
        return out_mask

    # Compute 2D grid bounds covering candidates
    x0 = float(np.min(pts[c_idx, 0])) - 1.5
    y0 = float(np.min(pts[c_idx, 1])) - 1.5
    x1 = float(np.max(pts[c_idx, 0])) + 1.5
    y1 = float(np.max(pts[c_idx, 1])) + 1.5
    nx = int(np.floor((x1 - x0) / cell_m)) + 3
    ny = int(np.floor((y1 - y0) / cell_m)) + 3
    if nx * ny > 4_000_000:
        return out_mask

    # Mask out points under/within ~0.90m of a verified roof
    if np.any(ver_roof):
        vr_idx = np.flatnonzero(ver_roof)
        vr_x = pts[vr_idx, 0]
        vr_y = pts[vr_idx, 1]
        in_box = (vr_x >= x0) & (vr_x <= x1) & (vr_y >= y0) & (vr_y <= y1)
        if np.any(in_box):
            rix = np.clip(np.floor((vr_x[in_box] - x0) / cell_m).astype(np.int32), 0, nx - 1)
            riy = np.clip(np.floor((vr_y[in_box] - y0) / cell_m).astype(np.int32), 0, ny - 1)
            roof_occ = np.zeros((ny, nx), dtype=bool)
            roof_occ[riy, rix] = True
            roof_dil = binary_dilation(roof_occ, iterations=4)  # ~1.0m facade shield
            cix_tmp = np.clip(np.floor((pts[c_idx, 0] - x0) / cell_m).astype(np.int32), 0, nx - 1)
            ciy_tmp = np.clip(np.floor((pts[c_idx, 1] - y0) / cell_m).astype(np.int32), 0, ny - 1)
            keep_open_sky = ~roof_dil[ciy_tmp, cix_tmp]
            c_idx = c_idx[keep_open_sky]
            if c_idx.size < 30:
                return out_mask
    else:
        roof_dil = None

    # Also build building-touch grid (for allowing shorter wall stubs abutting a building)
    bldg_touch = np.zeros((ny, nx), dtype=bool)
    b_idx = np.flatnonzero(cls == 6)
    if b_idx.size > 0:
        bx = pts[b_idx, 0]
        by = pts[b_idx, 1]
        in_b = (bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1)
        if np.any(in_b):
            bix = np.clip(np.floor((bx[in_b] - x0) / cell_m).astype(np.int32), 0, nx - 1)
            biy = np.clip(np.floor((by[in_b] - y0) / cell_m).astype(np.int32), 0, ny - 1)
            bldg_touch[biy, bix] = True
            bldg_touch = binary_dilation(bldg_touch, iterations=5)  # ~1.25m

    # 3. Quantize open-sky candidates into 0.25m BEV cells
    cix = np.clip(np.floor((pts[c_idx, 0] - x0) / cell_m).astype(np.int32), 0, nx - 1)
    ciy = np.clip(np.floor((pts[c_idx, 1] - y0) / cell_m).astype(np.int32), 0, ny - 1)
    ckey = ciy.astype(np.int64) * nx + cix.astype(np.int64)
    u_keys, inv, cell_cnt = np.unique(ckey, return_inverse=True, return_counts=True)
    m = u_keys.size
    if m < 6:
        return out_mask

    uy = (u_keys // nx).astype(np.int32)
    ux = (u_keys % nx).astype(np.int32)
    cell_xy = np.column_stack([x0 + (ux + 0.5) * cell_m, y0 + (uy + 0.5) * cell_m])

    # Per-cell height & verticality stats
    c_hag = hag_clean[c_idx]
    cell_hmax = np.full(m, -1e9, dtype=np.float32)
    cell_hmin = np.full(m, 1e9, dtype=np.float32)
    np.maximum.at(cell_hmax, inv, c_hag)
    np.minimum.at(cell_hmin, inv, c_hag)
    cell_nz = np.bincount(inv, weights=np.abs(geom.normals[c_idx, 2]), minlength=m) / np.maximum(cell_cnt, 1)

    # 4. Local 2.25m 2D XY Structure Tensor (fast cKDTree on M cells)
    tree = cKDTree(cell_xy)
    nbr_lists = tree.query_ball_point(cell_xy, r=window_r_m)

    is_ribbon_seed = np.zeros(m, dtype=bool)
    for j in range(m):
        nbrs = nbr_lists[j]
        if len(nbrs) < 5:
            continue
        nb_arr = np.asarray(nbrs, dtype=np.int32)
        if float(cell_hmax[j]) < 0.45:
            continue
        # Ground-anchored check in local neighborhood
        if float(np.min(cell_hmin[nb_arr])) > 0.75:
            continue
        # Uniform top-height profile along the wall/fence
        if float(np.std(cell_hmax[nb_arr])) > 0.58:
            continue

        xy_n = cell_xy[nb_arr]
        mean_xy = np.mean(xy_n, axis=0)
        dxy = xy_n - mean_xy
        # 2x2 covariance
        cxx = float(np.mean(dxy[:, 0] * dxy[:, 0]))
        cyy = float(np.mean(dxy[:, 1] * dxy[:, 1]))
        cxy = float(np.mean(dxy[:, 0] * dxy[:, 1]))
        tr = cxx + cyy
        if tr < 1e-6:
            continue
        disc = float(np.sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy)))
        l1 = 0.5 * (tr + disc)
        l2 = max(0.0, 0.5 * (tr - disc))
        lin_2d = l1 / (l1 + l2 + 1e-9)
        if lin_2d < 0.86:
            continue

        # Principal axis (along wall) and perpendicular axis (wall thickness)
        if abs(cxy) > 1e-9:
            vx, vy = l1 - cyy, cxy
        elif cxx >= cyy:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0
        vnorm = float(np.hypot(vx, vy)) + 1e-12
        vx /= vnorm
        vy /= vnorm

        proj_along = dxy[:, 0] * vx + dxy[:, 1] * vy
        proj_perp = np.abs(-dxy[:, 0] * vy + dxy[:, 1] * vx)
        along_span = float(np.max(proj_along) - np.min(proj_along))
        perp_p90 = float(np.percentile(proj_perp, 90))

        # Must be elongated (>= 1.5m along window) and thin (half-width <= 0.62m -> full width <= 1.24m)
        if along_span < 1.50 or perp_p90 > 0.62:
            continue

        # Car/vehicle roof guard: reject wide flat-topped objects
        mean_nz = float(np.mean(cell_nz[nb_arr]))
        if mean_nz >= 0.72 and perp_p90 >= 0.45:
            continue

        is_ribbon_seed[j] = True

    if not np.any(is_ribbon_seed):
        return out_mask

    # 5. Corner Rescue + Small Gap Bridging (<= 0.50m) + Connected Ribbon Filtering
    cand_grid = np.zeros((ny, nx), dtype=bool)
    cand_grid[uy, ux] = True
    seed_grid = np.zeros((ny, nx), dtype=bool)
    seed_grid[uy[is_ribbon_seed], ux[is_ribbon_seed]] = True

    # Dilate seeds by 2 cells (0.50m) & intersect with candidate cells -> reconnects 90-deg L/T corners!
    rescued_grid = binary_dilation(seed_grid, iterations=2) & cand_grid
    # Bridge tiny 1-cell scan/post gaps for component labeling without adding non-candidate cells
    bridge_grid = binary_dilation(rescued_grid, iterations=1)
    lbl_grid, n_comp = cc_label(bridge_grid, structure=np.ones((3, 3), dtype=np.int32))
    if n_comp == 0:
        return out_mask

    # Map each candidate point to its ribbon component (only points inside rescued_grid)
    pt_in_rescued = rescued_grid[ciy, cix]
    if not np.any(pt_in_rescued):
        return out_mask

    pt_lbl = np.where(pt_in_rescued, lbl_grid[ciy, cix], 0)
    comp_cnts = np.bincount(pt_lbl, minlength=n_comp + 1)

    for cid in range(1, n_comp + 1):
        if comp_cnts[cid] < 35:
            continue
        sel = pt_lbl == cid
        g_pts = c_idx[sel]

        # Span check (shorter stubs allowed if touching an ASPRS 6 building)
        sx = float(np.ptp(pts[g_pts, 0]))
        sy = float(np.ptp(pts[g_pts, 1]))
        touches_bldg = bool(np.any(bldg_touch[ciy[sel], cix[sel]]))
        min_span = 1.4 if touches_bldg else 2.4
        if max(sx, sy) < min_span:
            continue

        # Height sanity check
        h_p90 = float(np.percentile(hag_clean[g_pts], 90))
        if h_p90 < 0.50 or h_p90 > 3.65:
            continue

        # Color sanity check (never flip green hedges)
        if exg is not None and exg.shape[0] == n:
            if float(np.median(exg[g_pts])) >= 0.045:
                continue

        out_mask[g_pts] = True

    return out_mask
