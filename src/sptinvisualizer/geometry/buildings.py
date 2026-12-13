"""Building and roof-plane geometric evidence extraction.

Keeps geometric building evidence strictly separate from final ASPRS labels.
Supports flat roofs, sloped roofs, sparse roof returns, and detection of
tree-canopy overhangs above roof planes. All thresholds are configurable
experimental ranges per Revision 3.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class BuildingEvidence:
    """Geometric evidence for building roofs and canopy overhangs."""

    roof_plane_mask: np.ndarray
    building_evidence_score: np.ndarray
    plane_ids: np.ndarray
    overhang_mask: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_BUILDING_CONFIG: dict[str, Any] = {
    "min_hag": 2.0,
    "max_hag": 80.0,
    "min_planarity": 0.45,
    "sparse_min_planarity": 0.25,
    "sparse_dales_prob_threshold": 0.65,
    "max_scattering": 0.35,
    "max_roof_tilt_deg": 60.0,
    "region_grow_radius": 1.25,
    "plane_distance_threshold": 0.25,
    "normal_angle_threshold_deg": 18.0,
    "min_plane_points": 12,
    "min_sparse_plane_points": 6,
    "min_plane_area_m2": 3.0,
    "overhang_xy_radius": 1.5,
    "overhang_height_margin": 1.2,
    "overhang_max_height_above_roof": 25.0,
    "overhang_max_planarity": 0.55,
    "dales_weight": 0.45,
    "geom_weight": 0.55,
    "normal_k_neighbors": 12,
}


def _get_feature(pca_features: Any, key: str) -> Optional[np.ndarray]:
    if pca_features is None:
        return None
    if isinstance(pca_features, Mapping):
        val = pca_features.get(key)
    else:
        val = getattr(pca_features, key, None)
    return None if val is None else np.asarray(val)


def _merge_config(config: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    cfg = dict(DEFAULT_BUILDING_CONFIG)
    if config is not None:
        for k, v in config.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def _estimate_local_normals(xyz: np.ndarray, indices: np.ndarray, k: int = 12) -> np.ndarray:
    """Estimate upward-oriented unit surface normals for a subset of points."""
    normals = np.zeros((indices.size, 3), dtype=np.float64)
    if indices.size == 0:
        return normals
    k_eff = min(max(k, 3), xyz.shape[0])
    tree = cKDTree(xyz)
    _, nn_idx = tree.query(xyz[indices], k=k_eff)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    for i in range(indices.size):
        pts = xyz[nn_idx[i]]
        centered = pts - np.mean(pts, axis=0, keepdims=True)
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = eigvecs[:, 0]
        if normal[2] < 0:
            normal = -normal
        norm = float(np.linalg.norm(normal))
        normals[i] = normal / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
    return normals


def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit plane centroid and upward-oriented unit normal via SVD."""
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        normal = normal / norm
    return centroid, normal


def _approx_xy_area(pts_xy: np.ndarray) -> float:
    """Fast oriented bounding-box area approximation in XY."""
    if pts_xy.shape[0] < 3:
        return 0.0
    centered = pts_xy - np.mean(pts_xy, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    spans = np.ptp(proj, axis=0)
    return float(spans[0] * spans[1])


def extract_building_evidence(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca_features: Any,
    dales_building_prob: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> BuildingEvidence:
    """Extract geometric roof-plane evidence and tree-overhang indicators.

    Args:
        xyz: Point coordinates of shape (N, 3) in metres.
        hag: Height above ground of shape (N,), may contain NaN where hag_valid == 0.
        hag_valid: HAG validity flags of shape (N,) (0=invalid, 1=triangulated, 2=fallback).
        pca_features: Mapping or object with per-point PCA features (`planarity`,
            `scattering`, optionally `verticality`, `normals`).
        dales_building_prob: Optional neural building probability array of shape (N,).
        config: Optional dict overriding experimental threshold defaults.

    Returns:
        BuildingEvidence with `roof_plane_mask`, `building_evidence_score`,
        `plane_ids`, `overhang_mask`, and `diagnostics`.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    n_points = pts.shape[0]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}")

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_val = np.asarray(hag_valid, dtype=np.uint8)
    cfg = _merge_config(config)

    roof_plane_mask = np.zeros(n_points, dtype=bool)
    building_score = np.zeros(n_points, dtype=np.float32)
    plane_ids = np.full(n_points, -1, dtype=np.int32)
    overhang_mask = np.zeros(n_points, dtype=bool)

    if n_points == 0:
        return BuildingEvidence(
            roof_plane_mask=roof_plane_mask,
            building_evidence_score=building_score,
            plane_ids=plane_ids,
            overhang_mask=overhang_mask,
            diagnostics={"n_points": 0, "n_planes": 0},
        )

    planarity = _get_feature(pca_features, "planarity")
    scattering = _get_feature(pca_features, "scattering")
    normals_all = _get_feature(pca_features, "normals")

    if planarity is None:
        planarity = np.zeros(n_points, dtype=np.float32)
    else:
        planarity = np.nan_to_num(planarity.astype(np.float32), nan=0.0)

    if scattering is None:
        scattering = np.zeros(n_points, dtype=np.float32)
    else:
        scattering = np.nan_to_num(scattering.astype(np.float32), nan=1.0)

    if dales_building_prob is not None:
        dales_prob = np.clip(np.nan_to_num(np.asarray(dales_building_prob, dtype=np.float32), nan=0.0), 0.0, 1.0)
    else:
        dales_prob = None

    # Strict HAG validity gating: never treat invalid/NaN HAG as valid height
    valid_elev = (hag_val > 0) & np.isfinite(hag_arr) & (hag_arr >= cfg["min_hag"]) & (hag_arr <= cfg["max_hag"])

    geom_planar = (planarity >= cfg["min_planarity"]) & (scattering <= cfg["max_scattering"])
    if dales_prob is not None:
        # Allow sparser roof points when neural building evidence is strong
        sparse_neural_roof = (
            (dales_prob >= cfg["sparse_dales_prob_threshold"])
            & (planarity >= cfg["sparse_min_planarity"])
            & (scattering <= min(0.5, cfg["max_scattering"] + 0.15))
        )
        candidate_mask = valid_elev & (geom_planar | sparse_neural_roof)
    else:
        candidate_mask = valid_elev & geom_planar

    cand_indices = np.flatnonzero(candidate_mask)
    if cand_indices.size == 0:
        if dales_prob is not None:
            building_score = (cfg["dales_weight"] * dales_prob * valid_elev.astype(np.float32)).astype(np.float32)
        return BuildingEvidence(
            roof_plane_mask=roof_plane_mask,
            building_evidence_score=building_score,
            plane_ids=plane_ids,
            overhang_mask=overhang_mask,
            diagnostics={
                "n_points": int(n_points),
                "n_candidates": 0,
                "n_planes": 0,
                "n_roof_points": 0,
                "n_overhang_points": 0,
            },
        )

    if normals_all is not None and normals_all.shape == (n_points, 3):
        cand_normals = np.asarray(normals_all[cand_indices], dtype=np.float64).copy()
        flip = cand_normals[:, 2] < 0
        cand_normals[flip] *= -1.0
        norms = np.linalg.norm(cand_normals, axis=1, keepdims=True)
        cand_normals = np.where(norms > 1e-12, cand_normals / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    else:
        cand_normals = _estimate_local_normals(pts, cand_indices, k=int(cfg["normal_k_neighbors"]))

    # Filter out steep vertical walls (keep flat and sloped roofs up to max_roof_tilt_deg)
    min_nz = float(np.cos(np.deg2rad(cfg["max_roof_tilt_deg"])))
    roof_tilt_ok = cand_normals[:, 2] >= min_nz
    cand_indices = cand_indices[roof_tilt_ok]
    cand_normals = cand_normals[roof_tilt_ok]

    if cand_indices.size == 0:
        return BuildingEvidence(
            roof_plane_mask=roof_plane_mask,
            building_evidence_score=building_score,
            plane_ids=plane_ids,
            overhang_mask=overhang_mask,
            diagnostics={"n_points": int(n_points), "n_candidates": 0, "n_planes": 0},
        )

    # Region growing for roof planes on candidate subset
    cand_pts = pts[cand_indices]
    cand_tree = cKDTree(cand_pts)
    neighbors_list = cand_tree.query_ball_point(cand_pts, r=float(cfg["region_grow_radius"]))
    cos_thresh = float(np.cos(np.deg2rad(cfg["normal_angle_threshold_deg"])))
    dist_thresh = float(cfg["plane_distance_threshold"])

    # Seed order: highest planarity first
    seed_order = np.argsort(-planarity[cand_indices])
    visited = np.zeros(cand_indices.size, dtype=bool)
    next_plane_id = 0
    accepted_planes: list[dict[str, Any]] = []

    for seed in seed_order:
        if visited[seed]:
            continue
        visited[seed] = True
        region = [int(seed)]
        queue = [int(seed)]
        seed_normal = cand_normals[seed]
        seed_pt = cand_pts[seed]

        while queue:
            curr = queue.pop()
            for nb in neighbors_list[curr]:
                if visited[nb]:
                    continue
                if float(np.dot(cand_normals[nb], seed_normal)) < cos_thresh:
                    continue
                if abs(float(np.dot(cand_pts[nb] - seed_pt, seed_normal))) > dist_thresh * 1.5:
                    continue
                visited[nb] = True
                region.append(int(nb))
                queue.append(int(nb))

        reg_arr = np.asarray(region, dtype=np.int64)
        global_idx = cand_indices[reg_arr]
        mean_dales = float(np.mean(dales_prob[global_idx])) if dales_prob is not None else 0.0

        min_pts_req = (
            int(cfg["min_sparse_plane_points"])
            if (dales_prob is not None and mean_dales >= cfg["sparse_dales_prob_threshold"])
            else int(cfg["min_plane_points"])
        )
        if reg_arr.size < min_pts_req:
            continue

        centroid, normal = _fit_plane_svd(cand_pts[reg_arr])
        if normal[2] < min_nz:
            continue

        plane_dists = np.abs((cand_pts[reg_arr] - centroid[None, :]) @ normal)
        inlier_local = plane_dists <= dist_thresh
        if int(np.sum(inlier_local)) < min_pts_req:
            continue

        inlier_global = global_idx[inlier_local]
        area_m2 = _approx_xy_area(pts[inlier_global, :2])
        if area_m2 < float(cfg["min_plane_area_m2"]) and mean_dales < cfg["sparse_dales_prob_threshold"]:
            continue

        roof_plane_mask[inlier_global] = True
        plane_ids[inlier_global] = next_plane_id
        accepted_planes.append(
            {
                "plane_id": next_plane_id,
                "n_points": int(inlier_global.size),
                "area_m2": area_m2,
                "tilt_deg": float(np.rad2deg(np.arccos(np.clip(normal[2], -1.0, 1.0)))),
                "mean_hag": float(np.mean(hag_arr[inlier_global])),
                "mean_dales_prob": mean_dales,
            }
        )
        next_plane_id += 1

    # Detect tree-canopy overhangs above accepted roof planes
    roof_indices = np.flatnonzero(roof_plane_mask)
    if roof_indices.size > 0:
        roof_xy_tree = cKDTree(pts[roof_indices, :2])
        non_roof_elev = valid_elev & (~roof_plane_mask)
        non_roof_idx = np.flatnonzero(non_roof_elev)
        if non_roof_idx.size > 0:
            dists, nn_roof = roof_xy_tree.query(
                pts[non_roof_idx, :2],
                distance_upper_bound=float(cfg["overhang_xy_radius"]),
            )
            within_xy = np.isfinite(dists) & (nn_roof < roof_indices.size)
            if np.any(within_xy):
                cand_oh = non_roof_idx[within_xy]
                ref_roof_z = pts[roof_indices[nn_roof[within_xy]], 2]
                dz_above = pts[cand_oh, 2] - ref_roof_z
                is_overhang = (
                    (dz_above >= float(cfg["overhang_height_margin"]))
                    & (dz_above <= float(cfg["overhang_max_height_above_roof"]))
                    & (planarity[cand_oh] <= float(cfg["overhang_max_planarity"]))
                )
                overhang_mask[cand_oh[is_overhang]] = True

    # Continuous building evidence score in [0, 1]
    geom_score = np.zeros(n_points, dtype=np.float32)
    geom_score[roof_plane_mask] = np.clip(
        0.55 + 0.45 * planarity[roof_plane_mask] - 0.25 * scattering[roof_plane_mask],
        0.0,
        1.0,
    )
    # Soft geometric support for non-roof elevated planar points (e.g., walls/eaves)
    wall_like = valid_elev & (~roof_plane_mask) & (~overhang_mask) & (planarity >= cfg["min_planarity"])
    geom_score[wall_like] = np.clip(0.35 * planarity[wall_like], 0.0, 0.45)

    if dales_prob is not None:
        w_d = float(cfg["dales_weight"])
        w_g = float(cfg["geom_weight"])
        w_sum = max(w_d + w_g, 1e-6)
        building_score = np.clip((w_g * geom_score + w_d * dales_prob) / w_sum, 0.0, 1.0).astype(np.float32)
        # Suppress building score on detected vegetation overhangs
        building_score[overhang_mask] *= 0.25
    else:
        building_score = geom_score

    return BuildingEvidence(
        roof_plane_mask=roof_plane_mask,
        building_evidence_score=building_score,
        plane_ids=plane_ids,
        overhang_mask=overhang_mask,
        diagnostics={
            "n_points": int(n_points),
            "n_candidates": int(cand_indices.size),
            "n_planes": int(len(accepted_planes)),
            "n_roof_points": int(np.sum(roof_plane_mask)),
            "n_overhang_points": int(np.sum(overhang_mask)),
            "planes": accepted_planes,
        },
    )
