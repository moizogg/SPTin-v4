"""Unified hierarchical classification resolver (Revision 3.1).

Combines ontology-aligned neural probabilities, SMRF/CSF ground evidence,
HAG validity, geometric building evidence, support-structure classification,
two-pass wire extraction, and anomaly flags into final ASPRS LAS 1.4 classes
and documented Extra Bytes arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from .ontology import (
    ASPRS_BUILDING,
    ASPRS_GROUND,
    ASPRS_HIGH_VEGETATION,
    ASPRS_LOW_VEGETATION,
    ASPRS_MEDIUM_VEGETATION,
    ASPRS_ROAD,
    ASPRS_UNCLASSIFIED,
    ASPRS_UTILITY_LIGHT_POLE,
    ASPRS_WATER,
    ASPRS_WIRE_CONDUCTOR,
    ASPRS_WIRE_CONNECTOR,
    ASPRS_WIRE_GUARD,
    ASSET_TYPE_NONE,
    CanonicalHierarchicalOntology,
)
from .uncertainty import apply_abstention, compute_jsd

# Classification provenance codes (uint8 Extra Byte `classification_source`)
SOURCE_UNCLASSIFIED: int = 0
SOURCE_NEURAL_DALES: int = 1
SOURCE_GROUND_FILTER: int = 2
SOURCE_GEOM_BUILDING: int = 3
SOURCE_GEOM_SUPPORT: int = 4
SOURCE_GEOM_WIRE: int = 5
SOURCE_FUSED: int = 6
SOURCE_ABSTAINED: int = 7


@dataclass
class ResolvedClassification:
    """Final per-point classification and Revision 3.1 LAS Extra Bytes arrays."""

    asprs_class: np.ndarray          # uint8
    confidence: np.ndarray           # float32
    model_disagreement: np.ndarray   # float32
    asset_type: np.ndarray           # uint8
    object_id: np.ndarray            # uint32
    classification_source: np.ndarray  # uint8
    hag_valid: np.ndarray            # uint8
    anomaly_flag: np.ndarray         # uint8
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_RESOLVER_CONFIG: dict[str, Any] = {
    "min_confidence": 0.45,
    "max_jsd": 0.35,
    "low_veg_max_hag": 0.5,
    "med_veg_max_hag": 2.0,
    "building_geom_threshold": 0.55,
    "support_min_confidence": 0.50,
    "wire_min_score": 0.50,
    "ground_neural_min_prob": 0.35,
    "ground_override_prob": 0.65,
    "wire_object_id_offset": 100000,
    "building_object_id_offset": 200000,
}


def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _merge_config(config: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    cfg = dict(DEFAULT_RESOLVER_CONFIG)
    if config is not None:
        for k, v in config.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def resolve_classification(
    n_points: int,
    canonical_probs: Optional[Mapping[str, np.ndarray]],
    ground_result: Any = None,
    hag_result: Any = None,
    building_evidence: Any = None,
    support_result: Any = None,
    wire_result: Any = None,
    anomaly_flags: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> ResolvedClassification:
    """Resolve final ASPRS classes and Extra Bytes from all evidence sources.

    Args:
        n_points: Exact number of original LAS points.
        canonical_probs: Canonical parent-level probability dict from
            `CanonicalHierarchicalOntology.map_dales_to_canonical` (or None).
            Optionally includes `"extra_aligned_distributions"` (list of (N, C)
            matrices) for multi-model JSD computation.
        ground_result: Optional ground filtering result (dict or dataclass with
            `smrf_ground_mask`, `csf_ground_mask`, `ground_mask`, `agreement_mask`,
            `disagreement_mask`, optional `road_mask`).
        hag_result: Optional HAG result (dict or dataclass with `hag`, `hag_valid`).
        building_evidence: Optional `BuildingEvidence` from `geometry.buildings`.
        support_result: Optional `SupportClassificationResult` from `geometry.towers`.
        wire_result: Optional `WireExtractionResult` from `geometry.wire_candidates`.
        anomaly_flags: Optional uint8 array of shape (N,) from anomaly detection.
        config: Optional dict overriding resolver thresholds.

    Returns:
        ResolvedClassification with exact Revision 3.1 dtypes and length `n_points`.
    """
    n = int(n_points)
    cfg = _merge_config(config)

    asprs_class = np.full(n, ASPRS_UNCLASSIFIED, dtype=np.uint8)
    confidence = np.zeros(n, dtype=np.float32)
    model_disagreement = np.zeros(n, dtype=np.float32)
    asset_type = np.full(n, ASSET_TYPE_NONE, dtype=np.uint8)
    object_id = np.zeros(n, dtype=np.uint32)
    classification_source = np.full(n, SOURCE_UNCLASSIFIED, dtype=np.uint8)

    # Extract HAG and HAG validity
    hag_arr = _get_attr_or_key(hag_result, "hag", None)
    hag_valid_raw = _get_attr_or_key(hag_result, "hag_valid", None)
    if hag_valid_raw is not None:
        hag_valid = np.asarray(hag_valid_raw, dtype=np.uint8)
    else:
        hag_valid = np.zeros(n, dtype=np.uint8)
    if hag_arr is not None:
        hag_arr = np.asarray(hag_arr, dtype=np.float64)
    else:
        hag_arr = np.full(n, np.nan, dtype=np.float64)

    # Extract anomaly flags
    if anomaly_flags is not None:
        anomaly_arr = np.asarray(anomaly_flags, dtype=np.uint8)
    else:
        anomaly_arr = np.zeros(n, dtype=np.uint8)

    if n == 0:
        return ResolvedClassification(
            asprs_class=asprs_class,
            confidence=confidence,
            model_disagreement=model_disagreement,
            asset_type=asset_type,
            object_id=object_id,
            classification_source=classification_source,
            hag_valid=hag_valid,
            anomaly_flag=anomaly_arr,
            diagnostics={"n_points": 0},
        )

    # 1. Base canonical neural predictions (parent-level ontology)
    if canonical_probs is not None:
        aligned = CanonicalHierarchicalOntology.to_aligned_matrix(canonical_probs)
        if aligned.shape[0] != n:
            raise ValueError(f"canonical_probs length {aligned.shape[0]} != n_points {n}")

        # Optional multi-model JSD on ontology-aligned distributions
        extra_dists = canonical_probs.get("extra_aligned_distributions")
        if extra_dists:
            model_disagreement = compute_jsd([aligned, *extra_dists])

        best_idx = np.argmax(aligned, axis=1)
        best_prob = np.max(aligned, axis=1).astype(np.float32)

        parent_names = CanonicalHierarchicalOntology.PARENT_CLASSES
        # Map each parent index to initial conservative ASPRS class
        idx_terrain = parent_names.index("TERRAIN_SURFACE")
        idx_veg = parent_names.index("VEGETATION")
        idx_bldg = parent_names.index("BUILDING")
        idx_wire = parent_names.index("WIRE_CONDUCTOR")
        idx_support = parent_names.index("SUPPORT_STRUCTURE")
        idx_water = parent_names.index("WATER")

        asprs_class[best_idx == idx_terrain] = ASPRS_GROUND
        asprs_class[best_idx == idx_bldg] = ASPRS_BUILDING
        asprs_class[best_idx == idx_wire] = ASPRS_WIRE_CONDUCTOR
        asprs_class[best_idx == idx_support] = ASPRS_UTILITY_LIGHT_POLE
        asprs_class[best_idx == idx_water] = ASPRS_WATER

        # Stratify vegetation by valid HAG (never assume invalid HAG == 0)
        veg_mask = best_idx == idx_veg
        if np.any(veg_mask):
            valid_h = (hag_valid > 0) & np.isfinite(hag_arr)
            low_v = veg_mask & valid_h & (hag_arr < float(cfg["low_veg_max_hag"]))
            med_v = veg_mask & valid_h & (hag_arr >= float(cfg["low_veg_max_hag"])) & (hag_arr < float(cfg["med_veg_max_hag"]))
            high_v = veg_mask & valid_h & (hag_arr >= float(cfg["med_veg_max_hag"]))
            unk_v = veg_mask & (~valid_h)
            asprs_class[low_v] = ASPRS_LOW_VEGETATION
            asprs_class[med_v] = ASPRS_MEDIUM_VEGETATION
            asprs_class[high_v] = ASPRS_HIGH_VEGETATION
            asprs_class[unk_v] = ASPRS_MEDIUM_VEGETATION

        confidence[:] = best_prob
        classification_source[:] = SOURCE_NEURAL_DALES
        terrain_prob = aligned[:, idx_terrain]
    else:
        terrain_prob = np.zeros(n, dtype=np.float32)

    # 2. Ground / Terrain evidence (SMRF + CSF agreement; road only if explicitly validated)
    if ground_result is not None:
        smrf_mask = _get_attr_or_key(ground_result, "smrf_ground_mask", None)
        csf_mask = _get_attr_or_key(ground_result, "csf_ground_mask", None)
        primary_ground = _get_attr_or_key(ground_result, "ground_mask", smrf_mask)
        disagree_mask = _get_attr_or_key(ground_result, "disagreement_mask", None)
        road_mask = _get_attr_or_key(ground_result, "road_mask", None)

        if smrf_mask is not None and csf_mask is not None:
            smrf_b = np.asarray(smrf_mask, dtype=bool)
            csf_b = np.asarray(csf_mask, dtype=bool)
            both_ground = smrf_b & csf_b
            ground_disagree = smrf_b ^ csf_b
        elif primary_ground is not None:
            both_ground = np.asarray(primary_ground, dtype=bool)
            ground_disagree = (
                np.asarray(disagree_mask, dtype=bool)
                if disagree_mask is not None
                else np.zeros(n, dtype=bool)
            )
        else:
            both_ground = np.zeros(n, dtype=bool)
            ground_disagree = np.zeros(n, dtype=bool)

        # Record SMRF/CSF disagreement contribution where neural disagreement is lower
        model_disagreement = np.where(
            ground_disagree, np.maximum(model_disagreement, np.float32(0.25)), model_disagreement
        )

        # Confirmed terrain: both ground filters agree + neural terrain support (or no neural model)
        if canonical_probs is not None:
            confirmed_ground = both_ground & (terrain_prob >= float(cfg["ground_neural_min_prob"]))
            strong_ground = both_ground & (confidence < float(cfg["ground_override_prob"]))
            ground_assign = confirmed_ground | strong_ground
        else:
            ground_assign = both_ground

        asprs_class[ground_assign] = ASPRS_GROUND
        confidence[ground_assign] = np.maximum(confidence[ground_assign], np.float32(0.80))
        classification_source[ground_assign] = (
            SOURCE_FUSED if canonical_probs is not None else SOURCE_GROUND_FILTER
        )

        # Road is ONLY assigned when explicit validated road evidence is provided
        if road_mask is not None:
            road_b = np.asarray(road_mask, dtype=bool) & (asprs_class == ASPRS_GROUND)
            asprs_class[road_b] = ASPRS_ROAD
            classification_source[road_b] = SOURCE_FUSED

    # 3. Building geometric evidence refinement (excluding tree overhangs)
    if building_evidence is not None:
        roof_mask = np.asarray(_get_attr_or_key(building_evidence, "roof_plane_mask", np.zeros(n, dtype=bool)), dtype=bool)
        b_score = np.asarray(_get_attr_or_key(building_evidence, "building_evidence_score", np.zeros(n, dtype=np.float32)), dtype=np.float32)
        overhang_mask = np.asarray(_get_attr_or_key(building_evidence, "overhang_mask", np.zeros(n, dtype=bool)), dtype=bool)
        plane_ids = np.asarray(_get_attr_or_key(building_evidence, "plane_ids", np.full(n, -1, dtype=np.int32)), dtype=np.int32)

        bldg_accept = roof_mask & (~overhang_mask) & (b_score >= float(cfg["building_geom_threshold"]))
        asprs_class[bldg_accept] = ASPRS_BUILDING
        confidence[bldg_accept] = np.maximum(confidence[bldg_accept], b_score[bldg_accept])
        classification_source[bldg_accept] = (
            SOURCE_FUSED if canonical_probs is not None else SOURCE_GEOM_BUILDING
        )
        valid_pid = bldg_accept & (plane_ids >= 0)
        object_id[valid_pid] = (int(cfg["building_object_id_offset"]) + plane_ids[valid_pid]).astype(np.uint32)

    # 4. Support-structure refinement (utility pole, light pole, transmission tower)
    if support_result is not None:
        pt_asset = np.asarray(_get_attr_or_key(support_result, "point_asset_type", np.zeros(n, dtype=np.uint8)), dtype=np.uint8)
        pt_obj = np.asarray(_get_attr_or_key(support_result, "point_object_id", np.zeros(n, dtype=np.uint32)), dtype=np.uint32)
        cand_ids = np.asarray(_get_attr_or_key(support_result, "candidate_ids", np.zeros(0, dtype=np.int32)), dtype=np.int32)
        cand_classes = np.asarray(_get_attr_or_key(support_result, "asprs_classes", np.zeros(0, dtype=np.uint8)), dtype=np.uint8)
        cand_confs = np.asarray(_get_attr_or_key(support_result, "confidences", np.zeros(0, dtype=np.float32)), dtype=np.float32)

        min_sup_conf = float(cfg["support_min_confidence"])
        for i in range(cand_ids.size):
            cid = int(cand_ids[i])
            c_conf = float(cand_confs[i])
            if c_conf < min_sup_conf:
                continue
            mask = pt_obj == cid
            if not np.any(mask):
                continue
            asprs_class[mask] = cand_classes[i]
            asset_type[mask] = pt_asset[mask]
            object_id[mask] = np.uint32(cid)
            confidence[mask] = np.maximum(confidence[mask], np.float32(c_conf))
            classification_source[mask] = (
                SOURCE_FUSED if canonical_probs is not None else SOURCE_GEOM_SUPPORT
            )

    # 5. Two-pass wire extraction refinement (only when not abstained)
    if wire_result is not None and not bool(_get_attr_or_key(wire_result, "abstained", True)):
        cond_mask = np.asarray(_get_attr_or_key(wire_result, "conductor_mask", np.zeros(n, dtype=bool)), dtype=bool)
        guard_mask = np.asarray(_get_attr_or_key(wire_result, "guard_wire_mask", np.zeros(n, dtype=bool)), dtype=bool)
        conn_mask = np.asarray(_get_attr_or_key(wire_result, "connector_mask", np.zeros(n, dtype=bool)), dtype=bool)
        w_score = np.asarray(_get_attr_or_key(wire_result, "wire_evidence_score", np.zeros(n, dtype=np.float32)), dtype=np.float32)
        w_span = np.asarray(_get_attr_or_key(wire_result, "wire_span_id", np.zeros(n, dtype=np.int32)), dtype=np.int32)

        min_w = float(cfg["wire_min_score"])
        w_offset = int(cfg["wire_object_id_offset"])

        cond_ok = cond_mask & (w_score >= min_w)
        guard_ok = guard_mask & (w_score >= min_w)
        conn_ok = conn_mask & (w_score >= min_w)

        for mask_i, cls_code in (
            (cond_ok, ASPRS_WIRE_CONDUCTOR),
            (guard_ok, ASPRS_WIRE_GUARD),
            (conn_ok, ASPRS_WIRE_CONNECTOR),
        ):
            if np.any(mask_i):
                asprs_class[mask_i] = np.uint8(cls_code)
                confidence[mask_i] = np.maximum(confidence[mask_i], w_score[mask_i])
                classification_source[mask_i] = (
                    SOURCE_FUSED if canonical_probs is not None else SOURCE_GEOM_WIRE
                )
                has_span = mask_i & (w_span > 0)
                object_id[has_span] = (w_offset + w_span[has_span]).astype(np.uint32)

    # 6. Uncertainty abstention to ASPRS Class 1
    asprs_class, abstained_mask = apply_abstention(
        asprs_class,
        confidence,
        model_disagreement,
        min_confidence=float(cfg["min_confidence"]),
        max_jsd=float(cfg["max_jsd"]),
        unclassified_code=ASPRS_UNCLASSIFIED,
    )
    classification_source[abstained_mask] = SOURCE_ABSTAINED
    asset_type[abstained_mask] = ASSET_TYPE_NONE

    return ResolvedClassification(
        asprs_class=asprs_class.astype(np.uint8),
        confidence=np.clip(confidence, 0.0, 1.0).astype(np.float32),
        model_disagreement=np.clip(model_disagreement, 0.0, 1.0).astype(np.float32),
        asset_type=asset_type.astype(np.uint8),
        object_id=object_id.astype(np.uint32),
        classification_source=classification_source.astype(np.uint8),
        hag_valid=hag_valid.astype(np.uint8),
        anomaly_flag=anomaly_arr.astype(np.uint8),
        diagnostics={
            "n_points": n,
            "n_abstained": int(np.sum(abstained_mask)),
            "abstention_rate": float(np.mean(abstained_mask)),
            "mean_confidence": float(np.mean(confidence)),
            "mean_disagreement": float(np.mean(model_disagreement)),
        },
    )
