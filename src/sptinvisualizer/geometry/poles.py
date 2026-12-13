"""Vertical support-structure candidate extraction (poles and towers).

Uses anisotropic vertical slicing, local PCA verticality/linearity, height and
footprint geometry, and ground-contact checks strictly where `hag_valid > 0`
(rather than isotropic cylinder RANSAC alone).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class SupportCandidates:
    """Extracted vertical support-structure candidates."""

    candidate_ids: np.ndarray
    point_candidate_id: np.ndarray
    centroids_xy: np.ndarray
    heights: np.ndarray
    radii: np.ndarray
    scores: np.ndarray
    pole_type_hint: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_POLE_CONFIG: dict[str, Any] = {
    "min_hag": 0.3,
    "max_hag": 90.0,
    "min_verticality": 0.55,
    "min_linearity": 0.30,
    "dales_pole_threshold": 0.35,
    "cluster_xy_radius": 1.2,
    "cluster_z_scale": 0.15,
    "min_cluster_points": 10,
    "min_height_m": 2.5,
    "max_footprint_radius_m": 6.5,
    "slice_height_m": 1.0,
    "min_populated_slices": 3,
    "max_ground_contact_hag": 1.8,
    "max_axis_drift_m": 1.5,
    "tower_height_hint_m": 14.0,
    "tower_radius_hint_m": 1.4,
    "pole_max_radius_hint_m": 0.9,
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
    cfg = dict(DEFAULT_POLE_CONFIG)
    if config is not None:
        for k, v in config.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def _empty_candidates(n_points: int, diagnostics: dict[str, Any]) -> SupportCandidates:
    return SupportCandidates(
        candidate_ids=np.zeros(0, dtype=np.int32),
        point_candidate_id=np.zeros(n_points, dtype=np.int32),
        centroids_xy=np.zeros((0, 2), dtype=np.float64),
        heights=np.zeros(0, dtype=np.float32),
        radii=np.zeros(0, dtype=np.float32),
        scores=np.zeros(0, dtype=np.float32),
        pole_type_hint=[],
        diagnostics=diagnostics,
    )


def _anisotropic_clusters(pts: np.ndarray, xy_radius: float, z_scale: float) -> tuple[int, np.ndarray]:
    """Cluster points using anisotropic distance (compressed Z) via connected components."""
    n = pts.shape[0]
    if n == 0:
        return 0, np.zeros(0, dtype=np.int32)
    scaled = np.column_stack([pts[:, 0], pts[:, 1], pts[:, 2] * z_scale])
    tree = cKDTree(scaled)
    pairs = tree.query_pairs(r=xy_radius, output_type="ndarray")
    if pairs.size == 0:
        return n, np.arange(n, dtype=np.int32)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(rows.size, dtype=np.uint8)
    graph = coo_matrix((data, (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    return int(n_comp), labels.astype(np.int32)


def extract_pole_candidates(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca_features: Any,
    dales_pole_prob: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> SupportCandidates:
    """Extract vertical support-structure candidates (poles and towers).

    Args:
        xyz: Point coordinates of shape (N, 3) in metres.
        hag: Height above ground of shape (N,), may contain NaN where hag_valid == 0.
        hag_valid: HAG validity flags of shape (N,).
        pca_features: Mapping or object with `verticality`, `linearity`, optionally `scattering`.
        dales_pole_prob: Optional neural pole parent probability array of shape (N,).
        config: Optional dict overriding experimental threshold defaults.

    Returns:
        SupportCandidates dataclass.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    n_points = pts.shape[0]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}")

    if n_points == 0:
        return _empty_candidates(0, {"n_points": 0, "n_candidates": 0})

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_val = np.asarray(hag_valid, dtype=np.uint8)
    cfg = _merge_config(config)

    verticality = _get_feature(pca_features, "verticality")
    linearity = _get_feature(pca_features, "linearity")

    if verticality is None:
        verticality = np.zeros(n_points, dtype=np.float32)
    else:
        verticality = np.nan_to_num(verticality.astype(np.float32), nan=0.0)

    if linearity is None:
        linearity = np.zeros(n_points, dtype=np.float32)
    else:
        linearity = np.nan_to_num(linearity.astype(np.float32), nan=0.0)

    if dales_pole_prob is not None:
        dales_prob = np.clip(np.nan_to_num(np.asarray(dales_pole_prob, dtype=np.float32), nan=0.0), 0.0, 1.0)
    else:
        dales_prob = None

    valid_hag_mask = (hag_val > 0) & np.isfinite(hag_arr)
    elev_ok = valid_hag_mask & (hag_arr >= float(cfg["min_hag"])) & (hag_arr <= float(cfg["max_hag"]))

    geom_vertical = (verticality >= float(cfg["min_verticality"])) & (linearity >= float(cfg["min_linearity"]))
    if dales_prob is not None:
        seed_mask = elev_ok & (geom_vertical | (dales_prob >= float(cfg["dales_pole_threshold"])))
    else:
        seed_mask = elev_ok & geom_vertical

    seed_indices = np.flatnonzero(seed_mask)
    if seed_indices.size < int(cfg["min_cluster_points"]):
        return _empty_candidates(
            n_points,
            {"n_points": int(n_points), "n_seed_points": int(seed_indices.size), "n_candidates": 0},
        )

    n_comp, comp_labels = _anisotropic_clusters(
        pts[seed_indices],
        xy_radius=float(cfg["cluster_xy_radius"]),
        z_scale=float(cfg["cluster_z_scale"]),
    )

    point_candidate_id = np.zeros(n_points, dtype=np.int32)
    cand_ids: list[int] = []
    centroids_xy: list[np.ndarray] = []
    heights: list[float] = []
    radii: list[float] = []
    scores: list[float] = []
    hints: list[str] = []
    cand_details: list[dict[str, Any]] = []

    next_id = 1
    slice_h = float(cfg["slice_height_m"])

    for comp in range(n_comp):
        local_idx = np.flatnonzero(comp_labels == comp)
        if local_idx.size < int(cfg["min_cluster_points"]):
            continue
        global_idx = seed_indices[local_idx]
        c_pts = pts[global_idx]
        c_hag = hag_arr[global_idx]
        c_hag_valid = valid_hag_mask[global_idx]

        # Height and ground contact (strictly where hag_valid > 0)
        valid_hags = c_hag[c_hag_valid]
        if valid_hags.size == 0:
            continue
        min_hag = float(np.min(valid_hags))
        max_hag = float(np.max(valid_hags))
        height = float(max(max_hag - min_hag, np.ptp(c_pts[:, 2])))
        if height < float(cfg["min_height_m"]):
            continue

        # Anisotropic vertical slicing analysis
        z_min = float(np.min(c_pts[:, 2]))
        z_max = float(np.max(c_pts[:, 2]))
        n_bins = max(1, int(np.ceil((z_max - z_min) / max(slice_h, 0.25))))
        slice_idx = np.clip(((c_pts[:, 2] - z_min) / max(slice_h, 0.25)).astype(np.int32), 0, n_bins - 1)

        slice_centroids: list[np.ndarray] = []
        slice_radii: list[float] = []
        for b in range(n_bins):
            s_mask = slice_idx == b
            if int(np.sum(s_mask)) < 2:
                continue
            s_xy = c_pts[s_mask, :2]
            sc = np.mean(s_xy, axis=0)
            slice_centroids.append(sc)
            dists = np.linalg.norm(s_xy - sc[None, :], axis=1)
            slice_radii.append(float(np.percentile(dists, 90)))

        n_pop_slices = len(slice_centroids)
        if n_pop_slices < int(cfg["min_populated_slices"]):
            continue

        sc_arr = np.vstack(slice_centroids)
        centroid_xy = np.median(sc_arr, axis=0)
        axis_drift = float(np.max(np.linalg.norm(sc_arr - centroid_xy[None, :], axis=1)))
        if axis_drift > float(cfg["max_axis_drift_m"]) and height < float(cfg["tower_height_hint_m"]):
            continue

        all_xy_dists = np.linalg.norm(c_pts[:, :2] - centroid_xy[None, :], axis=1)
        footprint_radius = float(np.percentile(all_xy_dists, 90))
        if footprint_radius > float(cfg["max_footprint_radius_m"]):
            continue

        ground_contact = min_hag <= float(cfg["max_ground_contact_hag"])
        aspect_ratio = height / max(2.0 * footprint_radius, 0.2)
        slice_coverage = float(n_pop_slices / max(n_bins, 1))
        mean_vert = float(np.mean(verticality[global_idx]))
        mean_dales = float(np.mean(dales_prob[global_idx])) if dales_prob is not None else 0.0

        # Score combining vertical continuity, aspect ratio, ground contact, and neural support
        geom_score = (
            0.35 * np.clip(slice_coverage, 0.0, 1.0)
            + 0.25 * np.clip(mean_vert, 0.0, 1.0)
            + 0.20 * np.clip(aspect_ratio / 6.0, 0.0, 1.0)
            + 0.20 * (1.0 if ground_contact else 0.3)
        )
        if dales_prob is not None:
            score = float(np.clip(0.55 * geom_score + 0.45 * mean_dales, 0.0, 1.0))
        else:
            score = float(np.clip(geom_score, 0.0, 1.0))

        # Conservative type hint (final sub-classification deferred to towers.py)
        if height >= float(cfg["tower_height_hint_m"]) and footprint_radius >= float(cfg["tower_radius_hint_m"]):
            hint = "tower_like"
        elif footprint_radius <= float(cfg["pole_max_radius_hint_m"]) and aspect_ratio >= 3.0:
            hint = "pole_like"
        else:
            hint = "generic_support"

        point_candidate_id[global_idx] = next_id
        cand_ids.append(next_id)
        centroids_xy.append(centroid_xy)
        heights.append(height)
        radii.append(footprint_radius)
        scores.append(score)
        hints.append(hint)
        cand_details.append(
            {
                "candidate_id": next_id,
                "n_points": int(global_idx.size),
                "height_m": height,
                "min_hag_m": min_hag,
                "max_hag_m": max_hag,
                "footprint_radius_m": footprint_radius,
                "n_populated_slices": n_pop_slices,
                "axis_drift_m": axis_drift,
                "ground_contact": ground_contact,
                "mean_dales_prob": mean_dales,
                "hint": hint,
            }
        )
        next_id += 1

    if not cand_ids:
        return _empty_candidates(
            n_points,
            {"n_points": int(n_points), "n_seed_points": int(seed_indices.size), "n_candidates": 0},
        )

    return SupportCandidates(
        candidate_ids=np.asarray(cand_ids, dtype=np.int32),
        point_candidate_id=point_candidate_id,
        centroids_xy=np.vstack(centroids_xy).astype(np.float64),
        heights=np.asarray(heights, dtype=np.float32),
        radii=np.asarray(radii, dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
        pole_type_hint=hints,
        diagnostics={
            "n_points": int(n_points),
            "n_seed_points": int(seed_indices.size),
            "n_candidates": len(cand_ids),
            "candidates": cand_details,
        },
    )
