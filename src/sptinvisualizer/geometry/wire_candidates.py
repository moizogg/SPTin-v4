"""Two-pass overhead wire extraction hypothesis (Revision 3.1).

Pass 1 (`pair_plausible_spans`):
    Generates spatially plausible span pairs between tentative support
    candidates without assuming every pair is electrified.

Pass 2 (`extract_conductor_candidates`):
    Combines neural wire evidence, local PCA linearity, valid HAG, and span
    corridor alignment, fits 3D catenaries via `catenary.fit_catenary_ransac`,
    refines support attachment counts, and abstains cleanly when evidence is
    sparse or noisy. NEVER invents synthetic LAS points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .catenary import CatenaryFitResult, fit_catenary_ransac
from .poles import SupportCandidates


@dataclass
class SpanHypothesis:
    """Spatially plausible candidate span between two support structures."""

    span_id: int
    support_a_id: int
    support_b_id: int
    start_xy: np.ndarray
    end_xy: np.ndarray
    length_m: float
    direction_xy: np.ndarray
    plausibility_score: float


@dataclass
class WireExtractionResult:
    """Output of Pass 2 conductor extraction and catenary validation."""

    conductor_mask: np.ndarray
    guard_wire_mask: np.ndarray
    connector_mask: np.ndarray
    wire_evidence_score: np.ndarray
    wire_span_id: np.ndarray
    spans: list[SpanHypothesis]
    catenary_fits: list[CatenaryFitResult]
    support_attachment_counts: dict[int, int]
    abstained: bool
    abstention_reason: Optional[str] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_WIRE_CONFIG: dict[str, Any] = {
    "min_span_length_m": 8.0,
    "max_span_length_m": 250.0,
    "max_degree_per_support": 4,
    "max_height_ratio_diff": 2.5,
    "min_wire_hag_m": 3.0,
    "max_wire_hag_m": 90.0,
    "min_linearity": 0.55,
    "dales_wire_threshold": 0.35,
    "span_corridor_half_width_m": 3.5,
    "connector_endpoint_radius_m": 1.5,
    "guard_wire_height_offset_m": 1.2,
    "catenary_inlier_threshold_m": 0.25,
    "catenary_max_iterations": 300,
    "catenary_min_inliers": 8,
    "catenary_min_span_length_m": 3.0,
    "free_cluster_radius_m": 2.0,
    "random_state": 42,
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
    cfg = dict(DEFAULT_WIRE_CONFIG)
    if config is not None:
        for k, v in config.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def pair_plausible_spans(
    support_candidates: SupportCandidates,
    config: Optional[Mapping[str, Any]] = None,
) -> list[SpanHypothesis]:
    """Pass 1: Generate spatially plausible span pairs between tentative supports.

    Does NOT assume all returned pairs are electrified; Pass 2 must validate
    each span against elevated linear/neural points and 3D catenary RANSAC.
    """
    cfg = _merge_config(config)
    n_cand = int(support_candidates.candidate_ids.size)
    if n_cand < 2:
        return []

    centroids = np.asarray(support_candidates.centroids_xy, dtype=np.float64)
    heights = np.asarray(support_candidates.heights, dtype=np.float64)
    scores = np.asarray(support_candidates.scores, dtype=np.float64)
    ids = np.asarray(support_candidates.candidate_ids, dtype=np.int32)

    min_len = float(cfg["min_span_length_m"])
    max_len = float(cfg["max_span_length_m"])
    max_deg = int(cfg["max_degree_per_support"])
    max_h_ratio = float(cfg["max_height_ratio_diff"])

    raw_pairs: list[tuple[float, int, int, float, np.ndarray]] = []
    for i in range(n_cand):
        for j in range(i + 1, n_cand):
            delta = centroids[j] - centroids[i]
            dist = float(np.linalg.norm(delta))
            if dist < min_len or dist > max_len:
                continue
            h_lo = max(min(heights[i], heights[j]), 0.5)
            h_hi = max(heights[i], heights[j])
            if (h_hi / h_lo) > max_h_ratio:
                continue
            direction = delta / dist
            # Prefer shorter plausible spans with higher support confidence and compatible heights
            dist_term = 1.0 - (dist - min_len) / max(max_len - min_len, 1.0)
            height_sim = h_lo / h_hi
            plaus = float(np.clip(0.45 * dist_term + 0.30 * height_sim + 0.25 * 0.5 * (scores[i] + scores[j]), 0.0, 1.0))
            raw_pairs.append((plaus, i, j, dist, direction))

    # Sort descending by plausibility and greedily bound node degree
    raw_pairs.sort(key=lambda x: (-x[0], x[3]))
    degree: dict[int, int] = {int(cid): 0 for cid in ids}
    spans: list[SpanHypothesis] = []
    span_id = 1

    for plaus, i, j, dist, direction in raw_pairs:
        cid_a, cid_b = int(ids[i]), int(ids[j])
        if degree[cid_a] >= max_deg or degree[cid_b] >= max_deg:
            continue
        degree[cid_a] += 1
        degree[cid_b] += 1
        spans.append(
            SpanHypothesis(
                span_id=span_id,
                support_a_id=cid_a,
                support_b_id=cid_b,
                start_xy=centroids[i].copy(),
                end_xy=centroids[j].copy(),
                length_m=dist,
                direction_xy=direction.copy(),
                plausibility_score=plaus,
            )
        )
        span_id += 1

    return spans


def _cluster_3d_points(pts: np.ndarray, radius: float) -> tuple[int, np.ndarray]:
    n = pts.shape[0]
    if n == 0:
        return 0, np.zeros(0, dtype=np.int32)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if pairs.size == 0:
        return n, np.arange(n, dtype=np.int32)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    graph = coo_matrix((np.ones(rows.size, dtype=np.uint8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)
    return int(n_comp), labels.astype(np.int32)


def extract_conductor_candidates(
    xyz: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    pca_features: Any,
    dales_wire_prob: Optional[np.ndarray] = None,
    spans: Optional[Sequence[SpanHypothesis]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> WireExtractionResult:
    """Pass 2: Extract and validate overhead conductor points via 3D Catenary RANSAC.

    Never invents synthetic LAS points; all output masks strictly index the
    original N input points. Abstains cleanly when candidate evidence is too
    sparse or noisy to validate a physical catenary.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    n_points = pts.shape[0]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}")

    cfg = _merge_config(config)
    span_list = list(spans) if spans is not None else []

    conductor_mask = np.zeros(n_points, dtype=bool)
    guard_wire_mask = np.zeros(n_points, dtype=bool)
    connector_mask = np.zeros(n_points, dtype=bool)
    wire_score = np.zeros(n_points, dtype=np.float32)
    wire_span_id = np.zeros(n_points, dtype=np.int32)
    attachment_counts: dict[int, int] = {}

    if n_points == 0:
        return WireExtractionResult(
            conductor_mask=conductor_mask,
            guard_wire_mask=guard_wire_mask,
            connector_mask=connector_mask,
            wire_evidence_score=wire_score,
            wire_span_id=wire_span_id,
            spans=span_list,
            catenary_fits=[],
            support_attachment_counts=attachment_counts,
            abstained=True,
            abstention_reason="empty_point_cloud",
            diagnostics={"n_points": 0},
        )

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_val = np.asarray(hag_valid, dtype=np.uint8)

    linearity = _get_feature(pca_features, "linearity")
    if linearity is None:
        linearity = np.zeros(n_points, dtype=np.float32)
    else:
        linearity = np.nan_to_num(linearity.astype(np.float32), nan=0.0)

    if dales_wire_prob is not None:
        dales_prob = np.clip(np.nan_to_num(np.asarray(dales_wire_prob, dtype=np.float32), nan=0.0), 0.0, 1.0)
    else:
        dales_prob = None

    # Strict valid-HAG elevated gating
    valid_elev = (
        (hag_val > 0)
        & np.isfinite(hag_arr)
        & (hag_arr >= float(cfg["min_wire_hag_m"]))
        & (hag_arr <= float(cfg["max_wire_hag_m"]))
    )

    if dales_prob is not None:
        cand_mask = valid_elev & (
            (linearity >= float(cfg["min_linearity"])) | (dales_prob >= float(cfg["dales_wire_threshold"]))
        )
    else:
        cand_mask = valid_elev & (linearity >= float(cfg["min_linearity"]))

    cand_indices = np.flatnonzero(cand_mask)
    min_inliers = int(cfg["catenary_min_inliers"])

    if cand_indices.size < min_inliers:
        return WireExtractionResult(
            conductor_mask=conductor_mask,
            guard_wire_mask=guard_wire_mask,
            connector_mask=connector_mask,
            wire_evidence_score=wire_score,
            wire_span_id=wire_span_id,
            spans=span_list,
            catenary_fits=[],
            support_attachment_counts=attachment_counts,
            abstained=True,
            abstention_reason=f"insufficient_wire_candidates:{cand_indices.size}<{min_inliers}",
            diagnostics={"n_points": int(n_points), "n_candidates": int(cand_indices.size)},
        )

    catenary_fits: list[CatenaryFitResult] = []
    half_width = float(cfg["span_corridor_half_width_m"])
    endpoint_r = float(cfg["connector_endpoint_radius_m"])
    guard_offset = float(cfg["guard_wire_height_offset_m"])
    inlier_thresh = float(cfg["catenary_inlier_threshold_m"])
    max_iter = int(cfg["catenary_max_iterations"])
    min_span_len = float(cfg["catenary_min_span_length_m"])
    base_seed = int(cfg["random_state"])

    cand_pts = pts[cand_indices]

    if span_list:
        for sp in span_list:
            rel_xy = cand_pts[:, :2] - sp.start_xy[None, :]
            along = rel_xy @ sp.direction_xy
            normal_xy = np.array([-sp.direction_xy[1], sp.direction_xy[0]], dtype=np.float64)
            lateral = np.abs(rel_xy @ normal_xy)
            in_corridor = (along >= -endpoint_r) & (along <= sp.length_m + endpoint_r) & (lateral <= half_width)
            corridor_local = np.flatnonzero(in_corridor)
            if corridor_local.size < min_inliers:
                continue

            corridor_global = cand_indices[corridor_local]
            fit = fit_catenary_ransac(
                pts[corridor_global],
                inlier_threshold=inlier_thresh,
                max_iterations=max_iter,
                min_inliers=min_inliers,
                random_state=base_seed + sp.span_id,
                min_span_length=min_span_len,
            )
            if not fit.valid:
                continue

            catenary_fits.append(fit)
            inlier_global = corridor_global[fit.inlier_mask]
            conductor_mask[inlier_global] = True
            wire_span_id[inlier_global] = sp.span_id

            # Compute per-inlier evidence score
            res_norm = np.clip(1.0 - fit.residual_distances[fit.inlier_mask] / max(inlier_thresh, 1e-6), 0.0, 1.0)
            geom_s = 0.6 * res_norm + 0.4 * linearity[inlier_global]
            if dales_prob is not None:
                score_vals = np.clip(0.55 * geom_s + 0.45 * dales_prob[inlier_global], 0.0, 1.0)
            else:
                score_vals = np.clip(geom_s, 0.0, 1.0)
            wire_score[inlier_global] = np.maximum(wire_score[inlier_global], score_vals.astype(np.float32))

            # Refine support attachments and identify wire-structure connectors near endpoints
            d_start = np.linalg.norm(pts[inlier_global, :2] - sp.start_xy[None, :], axis=1)
            d_end = np.linalg.norm(pts[inlier_global, :2] - sp.end_xy[None, :], axis=1)
            if np.any(d_start <= endpoint_r * 2.5):
                attachment_counts[sp.support_a_id] = attachment_counts.get(sp.support_a_id, 0) + 1
            if np.any(d_end <= endpoint_r * 2.5):
                attachment_counts[sp.support_b_id] = attachment_counts.get(sp.support_b_id, 0) + 1
            conn_local = (d_start <= endpoint_r) | (d_end <= endpoint_r)
            connector_mask[inlier_global[conn_local]] = True

            # Check remaining non-inlier corridor points strictly above the validated conductor for guard wire
            rem_global = corridor_global[~fit.inlier_mask]
            if rem_global.size >= min_inliers:
                s_rem, _ = fit.project_points(pts[rem_global])
                z_cond = fit.evaluate_z(s_rem)
                above_mask = (pts[rem_global, 2] - z_cond) >= guard_offset
                above_global = rem_global[above_mask]
                if above_global.size >= min_inliers:
                    guard_fit = fit_catenary_ransac(
                        pts[above_global],
                        inlier_threshold=inlier_thresh,
                        max_iterations=max_iter,
                        min_inliers=min_inliers,
                        random_state=base_seed + 10000 + sp.span_id,
                        min_span_length=min_span_len,
                    )
                    if guard_fit.valid:
                        catenary_fits.append(guard_fit)
                        g_inliers = above_global[guard_fit.inlier_mask]
                        guard_wire_mask[g_inliers] = True
                        wire_span_id[g_inliers] = sp.span_id
                        wire_score[g_inliers] = np.maximum(
                            wire_score[g_inliers],
                            np.clip(0.75 * linearity[g_inliers] + 0.25, 0.0, 1.0).astype(np.float32),
                        )
    else:
        # Fallback without span pairs: cluster elevated linear candidates and fit catenaries
        n_comp, comp_labels = _cluster_3d_points(cand_pts, radius=float(cfg["free_cluster_radius_m"]))
        next_span_id = 1
        for comp in range(n_comp):
            local_idx = np.flatnonzero(comp_labels == comp)
            if local_idx.size < min_inliers:
                continue
            comp_global = cand_indices[local_idx]
            fit = fit_catenary_ransac(
                pts[comp_global],
                inlier_threshold=inlier_thresh,
                max_iterations=max_iter,
                min_inliers=min_inliers,
                random_state=base_seed + comp,
                min_span_length=min_span_len,
            )
            if not fit.valid:
                continue
            catenary_fits.append(fit)
            inlier_global = comp_global[fit.inlier_mask]
            conductor_mask[inlier_global] = True
            wire_span_id[inlier_global] = next_span_id
            res_norm = np.clip(1.0 - fit.residual_distances[fit.inlier_mask] / max(inlier_thresh, 1e-6), 0.0, 1.0)
            geom_s = 0.6 * res_norm + 0.4 * linearity[inlier_global]
            if dales_prob is not None:
                score_vals = np.clip(0.55 * geom_s + 0.45 * dales_prob[inlier_global], 0.0, 1.0)
            else:
                score_vals = np.clip(geom_s, 0.0, 1.0)
            wire_score[inlier_global] = np.maximum(wire_score[inlier_global], score_vals.astype(np.float32))
            next_span_id += 1

    # Connector points are distinct from conductor points
    conductor_mask[connector_mask] = False

    n_valid_fits = len(catenary_fits)
    abstained = n_valid_fits == 0
    reason = "no_valid_catenary_fits" if abstained else None

    return WireExtractionResult(
        conductor_mask=conductor_mask,
        guard_wire_mask=guard_wire_mask,
        connector_mask=connector_mask,
        wire_evidence_score=wire_score,
        wire_span_id=wire_span_id,
        spans=span_list,
        catenary_fits=catenary_fits,
        support_attachment_counts=attachment_counts,
        abstained=abstained,
        abstention_reason=reason,
        diagnostics={
            "n_points": int(n_points),
            "n_candidates": int(cand_indices.size),
            "n_spans_tested": len(span_list),
            "n_valid_catenaries": n_valid_fits,
            "n_conductor_points": int(np.sum(conductor_mask)),
            "n_guard_wire_points": int(np.sum(guard_wire_mask)),
            "n_connector_points": int(np.sum(connector_mask)),
            "abstained": abstained,
        },
    )
