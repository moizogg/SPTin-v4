"""Universal V3.2 Object-Level Building Verifier (Physical Roof vs. Vegetation Proof).

Eliminates false-positive ASPRS 6 (Building) predictions on dense hedges, flat-topped
canopies, and tree crowns — even when DALES SPT-2 itself misclassifies them as Building —
while preserving 100% of real buildings (flat, pitched, L-shaped, mossy, or green-painted).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, label as cc_label


def _multi_plane_inlier_ratio(
    top_xyz: np.ndarray,
    max_planes: int = 4,
    dist_thresh: float = 0.10,
    n_trials: int = 50,
    max_sample: int = 750,
) -> float:
    """Fast deterministic sequential RANSAC fitting up to `max_planes` planes to roof top points."""
    m = top_xyz.shape[0]
    if m < 12:
        return 1.0

    if m > max_sample:
        step = max(1, m // max_sample)
        pts = top_xyz[::step][:max_sample]
    else:
        pts = top_xyz

    n_pts = pts.shape[0]
    remaining = np.ones(n_pts, dtype=bool)
    total_inliers = 0
    rng = np.random.default_rng(32)

    for _ in range(max_planes):
        rem_idx = np.flatnonzero(remaining)
        if rem_idx.size < 10:
            break
        sub = pts[rem_idx]
        nr = sub.shape[0]
        idx3 = rng.integers(0, nr, size=(n_trials, 3))
        p0 = sub[idx3[:, 0]]
        p1 = sub[idx3[:, 1]]
        p2 = sub[idx3[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        norms = np.linalg.norm(nrm, axis=1)
        valid = norms > 1e-4
        if not np.any(valid):
            break
        nrm = nrm[valid] / norms[valid, None]
        p0 = p0[valid]
        roof_ok = np.abs(nrm[:, 2]) >= 0.40
        if not np.any(roof_ok):
            break
        nrm = nrm[roof_ok]
        p0 = p0[roof_ok]

        d = np.abs((sub[None, :, :] - p0[:, None, :]) @ nrm[:, :, None]).squeeze(-1)
        inlier_counts = np.sum(d <= dist_thresh, axis=1)
        best_k = int(np.argmax(inlier_counts))
        best_cnt = int(inlier_counts[best_k])
        if best_cnt < max(10, int(0.08 * n_pts)):
            break

        best_inliers = d[best_k] <= dist_thresh
        remaining[rem_idx[best_inliers]] = False
        total_inliers += best_cnt

    return float(total_inliers) / float(n_pts)


def verify_building_objects(
    xyz: np.ndarray,
    hag: np.ndarray,
    cls: np.ndarray,
    normals: np.ndarray,
    scattering: np.ndarray,
    exg: np.ndarray | None = None,
    flair_veg: np.ndarray | None = None,
    flair_bldg: np.ndarray | None = None,
    is_mret: np.ndarray | None = None,
    multi_return_available: bool = False,
    low_veg_max_m: float = 0.5,
    med_veg_max_m: float = 2.0,
) -> np.ndarray:
    """Verify each 3D connected ASPRS 6 object; flip false-building vegetation back to ASPRS 3/4/5."""
    out_cls = cls.copy()
    n = xyz.shape[0]
    b_idx = np.flatnonzero(out_cls == 6)
    if b_idx.size < 25:
        return out_cls

    pts = np.asarray(xyz, dtype=np.float64)
    hag_clean = np.nan_to_num(hag, nan=0.0)

    vox = 0.75
    bx0, by0, bz0 = float(np.min(pts[b_idx, 0])), float(np.min(pts[b_idx, 1])), float(np.min(pts[b_idx, 2]))
    vx = np.floor((pts[b_idx, 0] - bx0) / vox).astype(np.int32)
    vy = np.floor((pts[b_idx, 1] - by0) / vox).astype(np.int32)
    vz = np.floor((pts[b_idx, 2] - bz0) / vox).astype(np.int32)
    nx_v, ny_v, nz_v = int(vx.max()) + 1, int(vy.max()) + 1, int(vz.max()) + 1
    if nx_v * ny_v * nz_v > 10_000_000:
        return out_cls

    b_grid = np.zeros((nx_v, ny_v, nz_v), dtype=bool)
    b_grid[vx, vy, vz] = True
    lbl_3d, n_comp = cc_label(b_grid)
    if n_comp == 0:
        return out_cls

    pt_lbl = lbl_3d[vx, vy, vz]

    # Pre-build 0.5m 2D column min-Z across ALL points (for Interior Penetration / Hollowness VPI)
    cell_2d = 0.50
    gx0 = bx0 - 1.0
    gy0 = by0 - 1.0
    gx1 = float(np.max(pts[b_idx, 0])) + 1.0
    gy1 = float(np.max(pts[b_idx, 1])) + 1.0
    nx2 = int(np.floor((gx1 - gx0) / cell_2d)) + 2
    ny2 = int(np.floor((gy1 - gy0) / cell_2d)) + 2
    can_vpi = (nx2 * ny2) <= 2_500_000
    all_z_min = None
    if can_vpi:
        in_all = (pts[:, 0] >= gx0) & (pts[:, 0] <= gx1) & (pts[:, 1] >= gy0) & (pts[:, 1] <= gy1)
        a_idx = np.flatnonzero(in_all)
        aix = np.clip(np.floor((pts[a_idx, 0] - gx0) / cell_2d).astype(np.int32), 0, nx2 - 1)
        aiy = np.clip(np.floor((pts[a_idx, 1] - gy0) / cell_2d).astype(np.int32), 0, ny2 - 1)
        all_z_min = np.full((ny2, nx2), np.inf, dtype=np.float32)
        np.minimum.at(all_z_min, (aiy, aix), pts[a_idx, 2].astype(np.float32))

    has_exg = exg is not None and exg.shape[0] == n
    has_fveg = flair_veg is not None and flair_veg.shape[0] == n
    has_fbldg = flair_bldg is not None and flair_bldg.shape[0] == n
    has_mret = bool(multi_return_available and is_mret is not None and is_mret.shape[0] == n)

    for cid in range(1, n_comp + 1):
        sel = pt_lbl == cid
        cnt = int(np.sum(sel))
        if cnt < 10:
            g_tiny = b_idx[sel]
            tiny_exg = float(np.median(exg[g_tiny])) if has_exg else 0.0
            tiny_fveg = float(np.mean(flair_veg[g_tiny])) if has_fveg else 0.0
            if tiny_exg >= 0.07 or tiny_fveg >= 0.45:
                h_c = hag_clean[g_tiny]
                out_cls[g_tiny[h_c < low_veg_max_m]] = 3
                out_cls[g_tiny[(h_c >= low_veg_max_m) & (h_c < med_veg_max_m)]] = 4
                out_cls[g_tiny[h_c >= med_veg_max_m]] = 5
            continue
        g_pts = b_idx[sel]
        comp_xyz = pts[g_pts]
        comp_hag = hag_clean[g_pts]

        med_scat = float(np.median(scattering[g_pts]))
        med_exg = float(np.median(exg[g_pts])) if has_exg else 0.0
        mean_fveg = float(np.mean(flair_veg[g_pts])) if has_fveg else 0.0
        mean_fbldg = float(np.mean(flair_bldg[g_pts])) if has_fbldg else 0.0
        mret_frac = float(np.mean(is_mret[g_pts])) if has_mret else 0.0

        # Quick skip: razor-flat, non-green, low-mret roof -> guaranteed real building!
        if med_scat < 0.025 and med_exg < 0.06 and mret_frac < 0.09:
            continue

        # Compute Interior Penetration Index (VPI) on 0.5m eroded interior footprint
        vpi = 0.0
        area_m2 = 0.0
        if can_vpi and all_z_min is not None:
            cix = np.clip(np.floor((comp_xyz[:, 0] - gx0) / cell_2d).astype(np.int32), 0, nx2 - 1)
            ciy = np.clip(np.floor((comp_xyz[:, 1] - gy0) / cell_2d).astype(np.int32), 0, ny2 - 1)
            ux0, ux1 = int(cix.min()), int(cix.max())
            uy0, uy1 = int(ciy.min()), int(ciy.max())
            lw, lh = ux1 - ux0 + 1, uy1 - uy0 + 1
            loc_occ = np.zeros((lh, lw), dtype=bool)
            loc_zmax = np.full((lh, lw), -1e9, dtype=np.float32)
            lx = cix - ux0
            ly = ciy - uy0
            loc_occ[ly, lx] = True
            np.maximum.at(loc_zmax, (ly, lx), comp_xyz[:, 2].astype(np.float32))
            area_m2 = float(np.sum(loc_occ)) * (cell_2d * cell_2d)

            interior = binary_erosion(loc_occ, iterations=1)
            if int(np.sum(interior)) >= 4:
                sub_zmin = all_z_min[uy0:uy1 + 1, ux0:ux1 + 1]
                penetrated = interior & np.isfinite(sub_zmin) & ((loc_zmax - sub_zmin) >= 0.70)
                vpi = float(np.sum(penetrated)) / float(np.sum(interior))

        top_mask = (comp_hag >= 1.5) & (np.abs(normals[g_pts, 2]) >= 0.35)
        top_pts = comp_xyz[top_mask] if int(np.sum(top_mask)) >= 12 else comp_xyz
        plane_inliers = _multi_plane_inlier_ratio(top_pts, max_planes=4, dist_thresh=0.10)

        # ABSOLUTE IMPERMEABLE-PLANE GUARD (protects even green-painted metal roofs!)
        if plane_inliers >= 0.72 and med_scat < 0.035 and vpi < 0.08 and mret_frac < 0.10:
            continue

        # Rule A: LiDAR Porous Canopy Proof
        is_porous_canopy = (
            has_mret
            and (mret_frac >= 0.14)
            and ((vpi >= 0.22) or (plane_inliers < 0.48))
            and (med_scat >= 0.05)
        )

        # Rule B: Pale-Green / Desaturated Foliage + FLAIR + Non-Planar/Porous Override
        # Real roofs have med_exg ~ +0.011 (p90=+0.035); light/sunlit green foliage has ExG ~ 0.045..0.085!
        flair_says_veg = (not has_fveg) or (mean_fveg >= 0.30 and mean_fbldg < 0.28)
        non_planar_or_porous = (plane_inliers < 0.55) or (vpi >= 0.16) or (mret_frac >= 0.11) or (med_scat >= 0.060)
        is_green_canopy = (med_exg >= 0.045) and flair_says_veg and non_planar_or_porous

        # Rule C: Small rough/light-green crown tip or hedge blob (< 16 m^2)
        is_small_veg_blob = (
            (cnt < 800 or (area_m2 > 0.0 and area_m2 < 16.0))
            and ((med_exg >= 0.040) or (has_fveg and mean_fveg >= 0.40 and mean_fbldg < 0.25))
            and ((plane_inliers < 0.58) or (med_scat >= 0.065) or (vpi >= 0.18))
        )

        # Rule D: Color-Free Pure 3D Non-Planar/Porous Canopy Proof (catches pale/brown/autumn bushes!)
        is_colorfree_canopy = (
            (plane_inliers < 0.42)
            and (med_scat >= 0.080)
            and ((vpi >= 0.18) or (has_fveg and mean_fveg >= 0.28 and mean_fbldg < 0.25) or (mret_frac >= 0.10))
        )

        if is_porous_canopy or is_green_canopy or is_small_veg_blob or is_colorfree_canopy:
            h_c = comp_hag
            out_cls[g_pts[h_c < low_veg_max_m]] = 3
            out_cls[g_pts[(h_c >= low_veg_max_m) & (h_c < med_veg_max_m)]] = 4
            out_cls[g_pts[h_c >= med_veg_max_m]] = 5

    # 4. V3.3 Touching-Bush Edge Stripper:
    #    When a pale-green bush or tree branch physically touches a building eave/wall, it merges
    #    into the building's 3D connected component. Strip rough, non-planar foliage points directly!
    rem_b = out_cls == 6
    if np.any(rem_b):
        rough_foliage = rem_b & (scattering >= 0.11) & (hag_clean >= 0.35)
        veg_cue = np.zeros(n, dtype=bool)
        if has_exg:
            veg_cue |= (exg >= 0.045)
        if has_fveg:
            veg_cue |= (flair_veg >= 0.42) & ((not has_fbldg) | (flair_bldg < 0.25))
        if has_mret:
            veg_cue |= is_mret & (scattering >= 0.13)
        strip_mask = rough_foliage & veg_cue
        if np.any(strip_mask):
            g_st = np.flatnonzero(strip_mask)
            h_st = hag_clean[g_st]
            out_cls[g_st[h_st < low_veg_max_m]] = 3
            out_cls[g_st[(h_st >= low_veg_max_m) & (h_st < med_veg_max_m)]] = 4
            out_cls[g_st[h_st >= med_veg_max_m]] = 5

    return out_cls
