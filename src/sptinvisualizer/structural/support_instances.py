"""Stage C: Bottom-up grounded pole & tower instance refinement (SPTinVisualizer v8.5).

Refines candidate support structures from Stage A using:
- Multiscale vertical PCA and ground-to-top structural continuity.
- Anisotropic shaft tracking for poles (NO blind fixed-radius cylinder expansion
  into surrounding tree canopy).
- 3D voxel structural connectivity for lattice transmission towers (preserving
  diagonal braces and cross-arms while rejecting adjacent foliage).
- Competing DALES vehicle (cars/trucks) and planar building rejection.
- Conservative Light Pole classification (ASPRS 64, asset_type=3) requiring
  road proximity and NO validated conductor span attachments.
- Stable `object_id` assignment per validated support instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from ..config.classes import ASPRSClass, AssetType
from .pcgrid_topology import SpanEdge, SupportCandidate, _pack_3d_cells


@dataclass
class RefinedSupportAsset:
    """Validated support structure asset after Stage C bottom-up refinement."""

    object_id: int
    source_support_id: int
    asprs_class: int
    asset_type: int
    centroid_xy: tuple[float, float]
    z_min: float
    z_max: float
    hag_min: float
    hag_max: float
    height_m: float
    xy_radius_m: float
    point_count: int
    has_span_attachment: bool
    near_road: bool
    mean_pylon_prob: float
    mean_pole_prob: float
    confidence: float


@dataclass
class SupportRefinementResult:
    """Point-aligned Stage C outputs and per-asset metadata."""

    object_id_per_point: np.ndarray     # (N,) uint32 (0 = none)
    asset_type_per_point: np.ndarray    # (N,) uint8  (AssetType)
    asprs_class_per_point: np.ndarray   # (N,) uint8  (0 = unset, 15 or 64)
    support_score_per_point: np.ndarray # (N,) float32 in [0, 1]
    assets: list[RefinedSupportAsset]
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_SUPPORT_REFINEMENT_CONFIG: dict[str, Any] = {
    "ground_contact_max_hag_m": 2.2,
    "min_pole_height_m": 3.0,
    "min_utility_pole_height_m": 5.0,
    "min_tower_height_m": 12.0,
    "tower_pylon_prob_threshold": 0.40,
    "tower_xy_radius_threshold_m": 1.8,
    "pole_shaft_radius_m": 0.45,
    "pole_slice_height_m": 0.8,
    "pole_max_center_drift_m": 0.40,
    "pole_veg_reject_prob": 0.65,
    "pole_bldg_reject_prob": 0.65,
    "vehicle_reject_prob": 0.45,
    "tower_voxel_size_m": 0.75,
    "tower_max_radius_m": 8.5,
    "tower_veg_reject_prob": 0.72,
    "light_pole_max_height_m": 13.5,
    "light_pole_road_radius_m": 8.0,
    "min_refined_points": 20,
    "object_id_start": 1,
}


def _grow_slender_pole_anisotropic(
    xyz: np.ndarray,
    hag: np.ndarray,
    local_idx: np.ndarray,
    seed_xy: tuple[float, float],
    z_min: float,
    z_max: float,
    pole_prob: np.ndarray,
    veg_prob: np.ndarray,
    bldg_prob: np.ndarray,
    veh_prob: np.ndarray,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Bottom-up anisotropic vertical shaft tracker for slender poles.

    Follows the pole centerline slice-by-slice from base to top with a tight
    radial tube so surrounding tree canopy or adjacent building walls are
    never absorbed into the pole instance.
    """
    if local_idx.size == 0:
        return np.zeros(0, dtype=np.int64)

    pts = xyz[local_idx]
    dz_slice = float(cfg["pole_slice_height_m"])
    shaft_r = float(cfg["pole_shaft_radius_m"])
    max_drift = float(cfg["pole_max_center_drift_m"])
    veg_rej = float(cfg["pole_veg_reject_prob"])
    bldg_rej = float(cfg["pole_bldg_reject_prob"])
    veh_rej = float(cfg["vehicle_reject_prob"])

    cx, cy = float(seed_xy[0]), float(seed_xy[1])
    z_cursor = z_min
    selected: list[np.ndarray] = []

    while z_cursor <= z_max + dz_slice:
        in_z = (pts[:, 2] >= z_cursor) & (pts[:, 2] < z_cursor + dz_slice)
        if np.any(in_z):
            cand_local = np.flatnonzero(in_z)
            cand_pts = pts[cand_local]
            r = np.hypot(cand_pts[:, 0] - cx, cand_pts[:, 1] - cy)
            in_tube = r <= shaft_r
            if np.any(in_tube):
                tube_local = cand_local[in_tube]
                tube_global = local_idx[tube_local]
                # Reject foliage, building wall, or vehicle points unless pole evidence wins
                p_p = pole_prob[tube_global]
                p_v = veg_prob[tube_global]
                p_b = bldg_prob[tube_global]
                p_veh = veh_prob[tube_global]
                keep = (
                    (p_veh < veh_rej)
                    & ~((p_v >= veg_rej) & (p_p < 0.35))
                    & ~((p_b >= bldg_rej) & (p_p < 0.35))
                )
                if np.any(keep):
                    kept_local = tube_local[keep]
                    kept_global = tube_global[keep]
                    selected.append(kept_global)
                    # Gently update centerline toward median of kept shaft points
                    new_cx = float(np.median(pts[kept_local, 0]))
                    new_cy = float(np.median(pts[kept_local, 1]))
                    if np.hypot(new_cx - cx, new_cy - cy) <= max_drift:
                        cx = 0.5 * cx + 0.5 * new_cx
                        cy = 0.5 * cy + 0.5 * new_cy
        z_cursor += dz_slice

    if not selected:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(selected))


def _grow_lattice_tower_voxels(
    xyz: np.ndarray,
    local_idx: np.ndarray,
    seed_global_idx: np.ndarray,
    pylon_prob: np.ndarray,
    veg_prob: np.ndarray,
    veh_prob: np.ndarray,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """3D voxel-connected structural growth for lattice towers and cross-arms.

    Starts from grounded tower seed voxels and expands through 26-connected
    non-vegetation, non-vehicle structural voxels, preserving diagonal braces
    and cross-arms without leaking into disconnected nearby foliage.
    """
    if local_idx.size == 0 or seed_global_idx.size == 0:
        return seed_global_idx

    # Filter eligible structural points in local neighborhood
    p_pyl = pylon_prob[local_idx]
    p_veg = veg_prob[local_idx]
    p_veh = veh_prob[local_idx]
    eligible_mask = (p_veh < float(cfg["vehicle_reject_prob"])) & ~(
        (p_veg >= float(cfg["tower_veg_reject_prob"])) & (p_pyl < 0.30)
    )
    elig_global = local_idx[eligible_mask]
    if elig_global.size == 0:
        return seed_global_idx

    # Ensure all seeds are present in eligible pool
    elig_global = np.unique(np.concatenate([elig_global, seed_global_idx]))
    pts = xyz[elig_global]
    vsize = float(cfg["tower_voxel_size_m"])
    origin = np.min(pts, axis=0)
    ix = np.floor((pts[:, 0] - origin[0]) / vsize).astype(np.int32)
    iy = np.floor((pts[:, 1] - origin[1]) / vsize).astype(np.int32)
    iz = np.floor((pts[:, 2] - origin[2]) / vsize).astype(np.int32)
    keys = _pack_3d_cells(ix, iy, iz)

    uniq_keys, inv = np.unique(keys, return_inverse=True)
    bias = 1 << 20
    ux = ((uniq_keys >> 42) & 0x1FFFFF).astype(np.int32) - bias
    uy = ((uniq_keys >> 21) & 0x1FFFFF).astype(np.int32) - bias
    uz = (uniq_keys & 0x1FFFFF).astype(np.int32) - bias
    key_to_v = {int(k): i for i, k in enumerate(uniq_keys)}

    seed_set = set(int(x) for x in seed_global_idx)
    visited = np.zeros(len(uniq_keys), dtype=bool)
    queue: list[int] = []
    for pos, g_idx in enumerate(elig_global):
        if int(g_idx) in seed_set:
            v = int(inv[pos])
            if not visited[v]:
                visited[v] = True
                queue.append(v)

    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    q_pos = 0
    while q_pos < len(queue):
        v = queue[q_pos]
        q_pos += 1
        cx, cy, cz = int(ux[v]), int(uy[v]), int(uz[v])
        for dx, dy, dz in offsets:
            nk = (
                (((cx + dx + bias) & 0x1FFFFF) << 42)
                | (((cy + dy + bias) & 0x1FFFFF) << 21)
                | ((cz + dz + bias) & 0x1FFFFF)
            )
            nv = key_to_v.get(nk)
            if nv is not None and not visited[nv]:
                visited[nv] = True
                queue.append(nv)

    return elig_global[visited[inv]]


def refine_support_instances(
    xyz: np.ndarray,
    hag: np.ndarray,
    support_candidates: list[SupportCandidate],
    support_ids_per_point: np.ndarray,
    spans: Optional[list[SpanEdge]] = None,
    dales_probs: Optional[np.ndarray] = None,
    gridnet_probs: Optional[np.ndarray] = None,
    road_mask: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> SupportRefinementResult:
    """Run Stage C bottom-up refinement on candidate support structures.

    Args:
        xyz: (N, 3) point coordinates.
        hag: (N,) Height Above Ground array.
        support_candidates: List of `SupportCandidate` from Stage A.
        support_ids_per_point: (N,) int32 initial support IDs from Stage A.
        spans: Optional validated `SpanEdge` list from Stage A (identifies conductor attachments).
        dales_probs: Optional (N, 8) DALES probabilities.
        gridnet_probs: Optional (N, 11) GridNet-HD probabilities.
        road_mask: Optional (N,) boolean road surface mask (or inferred from GridNet road prob).
        config: Optional dict overriding `DEFAULT_SUPPORT_REFINEMENT_CONFIG`.

    Returns:
        `SupportRefinementResult` with point-aligned object IDs, asset types, and ASPRS codes.
    """
    cfg = dict(DEFAULT_SUPPORT_REFINEMENT_CONFIG)
    if config:
        cfg.update(config)

    n = int(xyz.shape[0])
    obj_id_pt = np.zeros(n, dtype=np.uint32)
    asset_type_pt = np.full(n, int(AssetType.NONE), dtype=np.uint8)
    asprs_pt = np.zeros(n, dtype=np.uint8)
    score_pt = np.zeros(n, dtype=np.float32)

    if n == 0 or not support_candidates:
        return SupportRefinementResult(
            object_id_per_point=obj_id_pt,
            asset_type_per_point=asset_type_pt,
            asprs_class_per_point=asprs_pt,
            support_score_per_point=score_pt,
            assets=[],
            diagnostics={"n_candidates": len(support_candidates), "n_refined": 0},
        )

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_ok = np.isfinite(hag_arr) & (hag_arr >= 0.2)

    pole_prob = (
        np.asarray(dales_probs[:, 6], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    veg_prob = (
        np.asarray(dales_probs[:, 1], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    bldg_prob = (
        np.asarray(dales_probs[:, 7], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    veh_prob = (
        np.asarray(dales_probs[:, 2], dtype=np.float32)
        + np.asarray(dales_probs[:, 3], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    pylon_prob = (
        np.asarray(gridnet_probs[:, 0], dtype=np.float32)
        if gridnet_probs is not None
        else np.zeros(n, dtype=np.float32)
    )

    if road_mask is not None:
        road_xy = xyz[np.asarray(road_mask, dtype=bool), :2]
    elif gridnet_probs is not None:
        road_xy = xyz[gridnet_probs[:, 8] >= 0.45, :2]
    else:
        road_xy = np.zeros((0, 2), dtype=np.float64)

    attached_support_ids: set[int] = set()
    if spans:
        for e in spans:
            attached_support_ids.add(int(e.support_u))
            attached_support_ids.add(int(e.support_v))

    assets: list[RefinedSupportAsset] = []
    next_oid = int(cfg["object_id_start"])
    rejected_ungrounded = 0
    rejected_vehicle = 0
    rejected_small = 0

    for cand in support_candidates:
        seed_idx = np.flatnonzero(support_ids_per_point == cand.support_id)
        if seed_idx.size < int(cfg["min_refined_points"]):
            rejected_small += 1
            continue

        cx, cy = cand.centroid_xy
        is_tower_cand = (
            cand.mean_pylon_prob >= float(cfg["tower_pylon_prob_threshold"])
            or (
                (cand.z_max - cand.z_min) >= float(cfg["min_tower_height_m"])
                and cand.xy_radius_m >= float(cfg["tower_xy_radius_threshold_m"])
            )
        )

        # Bounded spatial crop around candidate (avoids full-cloud KDTree overhead)
        search_r = float(cfg["tower_max_radius_m"]) if is_tower_cand else max(cand.xy_radius_m + 1.5, 2.5)
        box_mask = (
            hag_ok
            & (np.abs(xyz[:, 0] - cx) <= search_r)
            & (np.abs(xyz[:, 1] - cy) <= search_r)
            & (xyz[:, 2] >= cand.z_min - 2.0)
            & (xyz[:, 2] <= cand.z_max + 2.5)
        )
        local_idx = np.flatnonzero(box_mask)

        if is_tower_cand:
            refined_idx = _grow_lattice_tower_voxels(
                xyz=xyz,
                local_idx=local_idx,
                seed_global_idx=seed_idx,
                pylon_prob=pylon_prob,
                veg_prob=veg_prob,
                veh_prob=veh_prob,
                cfg=cfg,
            )
        else:
            refined_idx = _grow_slender_pole_anisotropic(
                xyz=xyz,
                hag=hag_arr,
                local_idx=local_idx,
                seed_xy=(cx, cy),
                z_min=cand.z_min - 1.5,
                z_max=cand.z_max + 1.5,
                pole_prob=pole_prob,
                veg_prob=veg_prob,
                bldg_prob=bldg_prob,
                veh_prob=veh_prob,
                cfg=cfg,
            )

        if refined_idx.size < int(cfg["min_refined_points"]):
            rejected_small += 1
            continue

        r_pts = xyz[refined_idx]
        r_hag = hag_arr[refined_idx]
        z_min_r, z_max_r = float(np.min(r_pts[:, 2])), float(np.max(r_pts[:, 2]))
        h_min_r, h_max_r = float(np.min(r_hag)), float(np.max(r_hag))
        height_r = z_max_r - z_min_r

        # Ground contact requirement (rejects floating canopy fragments)
        if h_min_r > float(cfg["ground_contact_max_hag_m"]):
            rejected_ungrounded += 1
            continue
        if height_r < float(cfg["min_pole_height_m"]):
            rejected_small += 1
            continue

        mean_veh = float(np.mean(veh_prob[refined_idx]))
        if mean_veh >= float(cfg["vehicle_reject_prob"]):
            rejected_vehicle += 1
            continue

        mean_pyl = float(np.mean(pylon_prob[refined_idx]))
        mean_pol = float(np.mean(pole_prob[refined_idx]))
        rcx, rcy = float(np.mean(r_pts[:, 0])), float(np.mean(r_pts[:, 1]))
        r_xy_rad = float(np.percentile(np.hypot(r_pts[:, 0] - rcx, r_pts[:, 1] - rcy), 95))
        has_span = cand.support_id in attached_support_ids

        # Road proximity check for conservative light pole distinction
        near_road = False
        if road_xy.shape[0] > 0:
            road_r = float(cfg["light_pole_road_radius_m"])
            in_road_box = (
                (np.abs(road_xy[:, 0] - rcx) <= road_r)
                & (np.abs(road_xy[:, 1] - rcy) <= road_r)
            )
            if np.any(in_road_box):
                d_road = np.hypot(road_xy[in_road_box, 0] - rcx, road_xy[in_road_box, 1] - rcy)
                near_road = bool(np.min(d_road) <= road_r)

        # Asset classification decision
        if is_tower_cand and (
            mean_pyl >= float(cfg["tower_pylon_prob_threshold"])
            or (height_r >= float(cfg["min_tower_height_m"]) and r_xy_rad >= float(cfg["tower_xy_radius_threshold_m"]))
        ):
            asprs_code = int(ASPRSClass.TRANSMISSION_TOWER)
            a_type = int(AssetType.TRANSMISSION_TOWER)
            conf = float(np.clip(0.55 + 0.40 * mean_pyl + (0.05 if has_span else 0.0), 0.0, 0.99))
        elif (not has_span) and near_road and (height_r <= float(cfg["light_pole_max_height_m"])):
            asprs_code = int(ASPRSClass.UTILITY_LIGHT_POLE)
            a_type = int(AssetType.LIGHT_POLE)
            conf = float(np.clip(0.50 + 0.35 * mean_pol, 0.0, 0.95))
        elif has_span or height_r >= float(cfg["min_utility_pole_height_m"]) or mean_pol >= 0.45:
            asprs_code = int(ASPRSClass.UTILITY_LIGHT_POLE)
            a_type = int(AssetType.UTILITY_POLE)
            conf = float(np.clip(0.50 + 0.35 * mean_pol + (0.10 if has_span else 0.0), 0.0, 0.98))
        else:
            rejected_small += 1
            continue

        obj_id_pt[refined_idx] = next_oid
        asset_type_pt[refined_idx] = a_type
        asprs_pt[refined_idx] = asprs_code
        score_pt[refined_idx] = np.maximum(score_pt[refined_idx], conf)

        assets.append(
            RefinedSupportAsset(
                object_id=next_oid,
                source_support_id=cand.support_id,
                asprs_class=asprs_code,
                asset_type=a_type,
                centroid_xy=(rcx, rcy),
                z_min=z_min_r,
                z_max=z_max_r,
                hag_min=h_min_r,
                hag_max=h_max_r,
                height_m=height_r,
                xy_radius_m=r_xy_rad,
                point_count=int(refined_idx.size),
                has_span_attachment=has_span,
                near_road=near_road,
                mean_pylon_prob=mean_pyl,
                mean_pole_prob=mean_pol,
                confidence=conf,
            )
        )
        next_oid += 1

    return SupportRefinementResult(
        object_id_per_point=obj_id_pt,
        asset_type_per_point=asset_type_pt,
        asprs_class_per_point=asprs_pt,
        support_score_per_point=score_pt,
        assets=assets,
        diagnostics={
            "n_candidates": len(support_candidates),
            "n_refined": len(assets),
            "n_towers": sum(1 for a in assets if a.asset_type == int(AssetType.TRANSMISSION_TOWER)),
            "n_utility_poles": sum(1 for a in assets if a.asset_type == int(AssetType.UTILITY_POLE)),
            "n_light_poles": sum(1 for a in assets if a.asset_type == int(AssetType.LIGHT_POLE)),
            "rejected_ungrounded": rejected_ungrounded,
            "rejected_vehicle": rejected_vehicle,
            "rejected_small": rejected_small,
        },
    )
