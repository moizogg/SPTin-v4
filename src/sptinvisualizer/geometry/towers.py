"""Support-structure classification (utility poles, light poles, transmission towers).

Distinguishes:
- Transmission tower: ASPRS 15, asset_type=1
- Utility pole: ASPRS 64, asset_type=2
- Light pole: ASPRS 64, asset_type=3
- Unvalidated / ambiguous support: kept as generic support parent (asset_type=0)

Uses footprint geometry, height, lattice scattering, vertical taper, and
optional conductor-attachment evidence. Never forces unvalidated child splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from .poles import SupportCandidates

ASPRS_TRANSMISSION_TOWER = 15
ASPRS_UTILITY_LIGHT_POLE = 64

ASSET_TYPE_GENERIC_SUPPORT = 0
ASSET_TYPE_TRANSMISSION_TOWER = 1
ASSET_TYPE_UTILITY_POLE = 2
ASSET_TYPE_LIGHT_POLE = 3


@dataclass
class SupportClassificationResult:
    """Classification of support-structure candidates into Revision 3.1 asset types."""

    candidate_ids: np.ndarray
    asset_types: np.ndarray
    asprs_classes: np.ndarray
    support_labels: list[str]
    confidences: np.ndarray
    point_asset_type: np.ndarray
    point_object_id: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_TOWER_CONFIG: dict[str, Any] = {
    "tower_min_height_m": 15.0,
    "tower_min_base_radius_m": 1.35,
    "tower_min_scattering": 0.28,
    "utility_pole_min_height_m": 6.5,
    "utility_pole_max_height_m": 22.0,
    "utility_pole_max_radius_m": 1.2,
    "light_pole_min_height_m": 2.8,
    "light_pole_max_height_m": 12.0,
    "light_pole_max_radius_m": 0.65,
    "min_validation_score": 0.50,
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
    cfg = dict(DEFAULT_TOWER_CONFIG)
    if config is not None:
        for k, v in config.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def classify_support_structures(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    support_candidates: SupportCandidates,
    pca_features: Any = None,
    wire_attachment_counts: Optional[Mapping[int, int]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> SupportClassificationResult:
    """Classify vertical support candidates into tower / utility pole / light pole / generic.

    Args:
        xyz: Point coordinates of shape (N, 3) in metres.
        hag: Height above ground of shape (N,).
        hag_valid: HAG validity flags of shape (N,).
        support_candidates: Output of `extract_pole_candidates`.
        pca_features: Optional mapping/object with `scattering` (used for lattice detection).
        wire_attachment_counts: Optional mapping `{candidate_id: n_attached_wires}` from Pass 2.
        config: Optional dict overriding classification thresholds.

    Returns:
        SupportClassificationResult with per-candidate and per-point asset types and object IDs.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    n_points = pts.shape[0]
    cfg = _merge_config(config)
    n_cand = int(support_candidates.candidate_ids.size)

    point_asset_type = np.zeros(n_points, dtype=np.uint8)
    point_object_id = np.zeros(n_points, dtype=np.uint32)

    if n_cand == 0:
        return SupportClassificationResult(
            candidate_ids=np.zeros(0, dtype=np.int32),
            asset_types=np.zeros(0, dtype=np.uint8),
            asprs_classes=np.zeros(0, dtype=np.uint8),
            support_labels=[],
            confidences=np.zeros(0, dtype=np.float32),
            point_asset_type=point_asset_type,
            point_object_id=point_object_id,
            diagnostics={"n_candidates": 0, "counts": {}},
        )

    scattering = _get_feature(pca_features, "scattering")
    if scattering is not None:
        scattering = np.nan_to_num(scattering.astype(np.float32), nan=0.0)

    asset_types = np.zeros(n_cand, dtype=np.uint8)
    asprs_classes = np.full(n_cand, ASPRS_UTILITY_LIGHT_POLE, dtype=np.uint8)
    support_labels: list[str] = []
    confidences = np.zeros(n_cand, dtype=np.float32)
    per_cand_diag: list[dict[str, Any]] = []

    attachments = wire_attachment_counts or {}

    for i in range(n_cand):
        cid = int(support_candidates.candidate_ids[i])
        pt_mask = support_candidates.point_candidate_id == cid
        c_pts = pts[pt_mask]
        height = float(support_candidates.heights[i])
        radius = float(support_candidates.radii[i])
        base_score = float(support_candidates.scores[i])
        centroid_xy = support_candidates.centroids_xy[i]
        n_attached = int(attachments.get(cid, 0))

        # Compute base vs upper radius to detect lattice tower taper or cross-arm spread
        if c_pts.shape[0] >= 6:
            z_lo = float(np.percentile(c_pts[:, 2], 30))
            z_hi = float(np.percentile(c_pts[:, 2], 70))
            xy_d = np.linalg.norm(c_pts[:, :2] - centroid_xy[None, :], axis=1)
            base_pts = xy_d[c_pts[:, 2] <= z_lo]
            top_pts = xy_d[c_pts[:, 2] >= z_hi]
            base_radius = float(np.percentile(base_pts, 90)) if base_pts.size > 0 else radius
            top_radius = float(np.percentile(top_pts, 90)) if top_pts.size > 0 else radius
        else:
            base_radius = radius
            top_radius = radius

        mean_scat = float(np.mean(scattering[pt_mask])) if (scattering is not None and np.any(pt_mask)) else 0.0

        # Evidence scores for each child class
        is_tall_wide = (
            height >= float(cfg["tower_min_height_m"])
            and max(radius, base_radius) >= float(cfg["tower_min_base_radius_m"])
        )
        lattice_evidence = mean_scat >= float(cfg["tower_min_scattering"]) or (
            base_radius > 1.25 * max(top_radius, 0.25) and base_radius >= float(cfg["tower_min_base_radius_m"])
        )
        has_crossarm = top_radius >= max(1.6 * max(base_radius, 0.15), 0.75)

        if base_score < float(cfg["min_validation_score"]):
            # Unvalidated: retain generic support parent without forcing a child split
            a_type = ASSET_TYPE_GENERIC_SUPPORT
            a_class = ASPRS_UTILITY_LIGHT_POLE
            label = "generic_support"
            conf = base_score
        elif is_tall_wide and (lattice_evidence or n_attached >= 2 or height >= 20.0):
            a_type = ASSET_TYPE_TRANSMISSION_TOWER
            a_class = ASPRS_TRANSMISSION_TOWER
            label = "transmission_tower"
            conf = float(np.clip(0.6 * base_score + 0.25 * float(lattice_evidence) + 0.15 * float(n_attached > 0), 0.0, 1.0))
        elif (
            float(cfg["utility_pole_min_height_m"]) <= height <= float(cfg["utility_pole_max_height_m"])
            and radius <= float(cfg["utility_pole_max_radius_m"])
            and (n_attached >= 1 or has_crossarm)
        ):
            a_type = ASSET_TYPE_UTILITY_POLE
            a_class = ASPRS_UTILITY_LIGHT_POLE
            label = "utility_pole"
            conf = float(np.clip(0.65 * base_score + 0.25 * float(n_attached >= 1) + 0.10 * float(has_crossarm), 0.0, 1.0))
        elif (
            float(cfg["light_pole_min_height_m"]) <= height <= float(cfg["light_pole_max_height_m"])
            and radius <= float(cfg["light_pole_max_radius_m"])
            and n_attached == 0
            and not has_crossarm
        ):
            a_type = ASSET_TYPE_LIGHT_POLE
            a_class = ASPRS_UTILITY_LIGHT_POLE
            label = "light_pole"
            conf = float(np.clip(0.75 * base_score + 0.15, 0.0, 1.0))
        else:
            # Ambiguous support structure: keep at generic support parent level
            a_type = ASSET_TYPE_GENERIC_SUPPORT
            a_class = ASPRS_UTILITY_LIGHT_POLE
            label = "generic_support"
            conf = float(np.clip(base_score * 0.85, 0.0, 1.0))

        asset_types[i] = a_type
        asprs_classes[i] = a_class
        support_labels.append(label)
        confidences[i] = conf

        point_asset_type[pt_mask] = a_type
        point_object_id[pt_mask] = np.uint32(cid)

        per_cand_diag.append(
            {
                "candidate_id": cid,
                "label": label,
                "asset_type": int(a_type),
                "asprs_class": int(a_class),
                "height_m": height,
                "radius_m": radius,
                "base_radius_m": base_radius,
                "top_radius_m": top_radius,
                "mean_scattering": mean_scat,
                "n_attached_wires": n_attached,
                "confidence": conf,
            }
        )

    counts = {
        lbl: int(sum(1 for x in support_labels if x == lbl))
        for lbl in ("transmission_tower", "utility_pole", "light_pole", "generic_support")
    }

    return SupportClassificationResult(
        candidate_ids=support_candidates.candidate_ids.copy(),
        asset_types=asset_types,
        asprs_classes=asprs_classes,
        support_labels=support_labels,
        confidences=confidences,
        point_asset_type=point_asset_type,
        point_object_id=point_object_id,
        diagnostics={"n_candidates": n_cand, "counts": counts, "details": per_cand_diag},
    )
