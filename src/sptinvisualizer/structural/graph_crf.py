"""Stage D.2: Sparse Superpoint Graph CRF / MRF joint inference (SPTinVisualizer v8.5).

Minimizes the structured energy:
    E(y) = sum_i psi_u(y_i)
         + lambda_spatial * sum_{(i,j) in E_spatial} w_ij * M_spatial(y_i, y_j)
         + lambda_topo    * sum_{(i,j) in E_topo}    w_ij * M_topo[type](y_i, y_j)

Key properties:
- **Non-Potts class-aware pairwise potentials:** Valid physical adjacencies
  (building–conductor, tower–conductor, tree–pole, road–building, ground–anything)
  are explicitly preserved with zero/low penalty, preventing over-smoothing of
  rare thin wires and poles.
- **Explicit Asset Topology factors:** Same-catenary and same-support edges enforce
  structural coherence across complete physical spans and poles/towers, eliminating
  mid-span wire↔building/veg breaks and half-pole↔veg splits.
- **Sparse Mean-Field Variational Inference:** Vectorized `np.add.at` message passing
  in O(E * K) time and O(S * K) RAM — never allocates dense S x S or N x N matrices.
- **Calibration Honesty:** All DALES and GridNet-HD inputs are explicitly documented
  as uncalibrated neural evidence scores (no supervised calibration without ground truth).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from ..config.classes import ASPRSClass, AssetType, ClassificationSource
from .superpoint_graph import (
    TOPO_INSULATOR_CONDUCTOR,
    TOPO_SAME_CATENARY,
    TOPO_SAME_SUPPORT,
    TOPO_SUPPORT_CONDUCTOR,
    SuperpointGraph,
)

# 11-state superpoint semantic ontology (vegetation split into 3/4/5 by HAG at point export)
CRF_STATES: tuple[str, ...] = (
    "UNCLASSIFIED",        # 0 -> ASPRS 1
    "GROUND",              # 1 -> ASPRS 2
    "VEGETATION",          # 2 -> ASPRS 3/4/5 (HAG tiered)
    "BUILDING",            # 3 -> ASPRS 6
    "ROAD",                # 4 -> ASPRS 11
    "WIRE_GUARD",          # 5 -> ASPRS 13
    "WIRE_CONDUCTOR",      # 6 -> ASPRS 14
    "TRANSMISSION_TOWER",  # 7 -> ASPRS 15 (asset_type=1)
    "WIRE_CONNECTOR",      # 8 -> ASPRS 16
    "UTILITY_POLE",        # 9 -> ASPRS 64 (asset_type=2)
    "LIGHT_POLE",          # 10 -> ASPRS 64 (asset_type=3)
)
N_CRF_STATES: int = len(CRF_STATES)

S_UNCLASS = 0
S_GROUND = 1
S_VEG = 2
S_BLDG = 3
S_ROAD = 4
S_GUARD = 5
S_COND = 6
S_TOWER = 7
S_CONN = 8
S_UPOLE = 9
S_LPOLE = 10

STATE_TO_ASPRS: np.ndarray = np.array(
    [
        int(ASPRSClass.UNCLASSIFIED),
        int(ASPRSClass.GROUND),
        int(ASPRSClass.HIGH_VEGETATION),  # refined to 3/4/5 using per-point HAG
        int(ASPRSClass.BUILDING),
        int(ASPRSClass.ROAD_SURFACE),
        int(ASPRSClass.WIRE_GUARD),
        int(ASPRSClass.WIRE_CONDUCTOR),
        int(ASPRSClass.TRANSMISSION_TOWER),
        int(ASPRSClass.WIRE_STRUCTURE_CONNECTOR),
        int(ASPRSClass.UTILITY_LIGHT_POLE),
        int(ASPRSClass.UTILITY_LIGHT_POLE),
    ],
    dtype=np.uint8,
)

STATE_TO_ASSET_TYPE: np.ndarray = np.array(
    [
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.NONE),
        int(AssetType.TRANSMISSION_TOWER),
        int(AssetType.NONE),
        int(AssetType.UTILITY_POLE),
        int(AssetType.LIGHT_POLE),
    ],
    dtype=np.uint8,
)


@dataclass
class GraphCRFResult:
    """Outputs of Stage D sparse superpoint CRF/MRF optimization."""

    sp_labels: np.ndarray               # (S,) int32 state index in [0, K-1]
    sp_marginals: np.ndarray            # (S, K) float32 variational beliefs (uncalibrated)
    point_asprs_class: np.ndarray       # (N,) uint8 final ASPRS class
    point_asset_type: np.ndarray        # (N,) uint8 final AssetType
    point_object_id: np.ndarray         # (N,) uint32 final stable object_id
    point_confidence: np.ndarray        # (N,) float32 uncalibrated belief score
    point_source: np.ndarray            # (N,) uint8 ClassificationSource
    energy_history: list[float]
    converged: bool
    n_iterations: int
    max_final_delta: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_CRF_CONFIG: dict[str, Any] = {
    "use_structural_cues": True,
    "use_vegetation_cues": True,
    "use_graph_inference": True,
    "lambda_spatial": 0.45,
    "lambda_topology": 1.35,
    "max_iters": 25,
    "tol": 1e-4,
    "damping": 0.55,
    "low_veg_max_hag_m": 0.5,
    "med_veg_max_hag_m": 2.0,
    "building_min_hag_m": 1.8,
    "ground_lock_fraction": 0.85,
}


def build_spatial_compatibility_matrix() -> np.ndarray:
    """Build non-Potts (K, K) spatial pairwise penalty matrix M_spatial(c1, c2).

    0.0 = fully compatible (same class or valid physical adjacency).
    Higher positive values penalize implausible local label flips across
    geometrically continuous neighbors.
    """
    K = N_CRF_STATES
    M = np.full((K, K), 0.35, dtype=np.float32)
    np.fill_diagonal(M, 0.0)

    def _set_sym(a: int, b: int, val: float) -> None:
        M[a, b] = val
        M[b, a] = val

    # Valid physical adjacencies MUST be preserved (zero/minimal penalty)
    for c in range(K):
        _set_sym(S_GROUND, c, 0.05)  # ground touches everything
    _set_sym(S_ROAD, S_GROUND, 0.02)
    _set_sym(S_ROAD, S_BLDG, 0.05)       # road–building boundary
    _set_sym(S_ROAD, S_LPOLE, 0.02)      # road–light pole
    _set_sym(S_ROAD, S_UPOLE, 0.05)
    _set_sym(S_BLDG, S_COND, 0.02)       # building–conductor crossing
    _set_sym(S_BLDG, S_GUARD, 0.02)
    _set_sym(S_TOWER, S_COND, 0.0)       # tower–conductor attachment
    _set_sym(S_TOWER, S_GUARD, 0.0)
    _set_sym(S_TOWER, S_CONN, 0.0)
    _set_sym(S_UPOLE, S_COND, 0.0)       # pole–conductor attachment
    _set_sym(S_UPOLE, S_CONN, 0.0)
    _set_sym(S_COND, S_CONN, 0.0)
    _set_sym(S_GUARD, S_CONN, 0.0)
    _set_sym(S_COND, S_GUARD, 0.08)
    _set_sym(S_VEG, S_UPOLE, 0.02)       # tree–pole adjacency (do NOT smooth pole into tree!)
    _set_sym(S_VEG, S_LPOLE, 0.02)
    _set_sym(S_VEG, S_TOWER, 0.02)       # tree–tower adjacency
    _set_sym(S_VEG, S_COND, 0.02)        # canopy–conductor proximity
    _set_sym(S_VEG, S_GUARD, 0.02)

    # Implausible local confusions we want to discourage across smooth surfaces
    _set_sym(S_BLDG, S_VEG, 0.45)        # roof vs dense tree crown noise
    _set_sym(S_BLDG, S_TOWER, 0.50)      # tower misclassified as building
    _set_sym(S_BLDG, S_UPOLE, 0.40)
    _set_sym(S_TOWER, S_UPOLE, 0.35)
    return M


def build_topology_compatibility_matrices() -> dict[int, np.ndarray]:
    """Build (K, K) pairwise potentials for each explicit Asset Topology edge type."""
    K = N_CRF_STATES

    # 1. Same-catenary curve: strongly reward wire consistency along the span
    M_cat = np.full((K, K), 0.90, dtype=np.float32)
    np.fill_diagonal(M_cat, 0.20)
    M_cat[S_COND, S_COND] = -0.35
    M_cat[S_GUARD, S_GUARD] = -0.35
    M_cat[S_COND, S_CONN] = -0.10
    M_cat[S_CONN, S_COND] = -0.10

    # 2. Same-support instance: strongly reward vertical tower/pole continuity
    M_sup = np.full((K, K), 0.85, dtype=np.float32)
    np.fill_diagonal(M_sup, 0.15)
    M_sup[S_TOWER, S_TOWER] = -0.40
    M_sup[S_UPOLE, S_UPOLE] = -0.40
    M_sup[S_LPOLE, S_LPOLE] = -0.35

    # 3. Support <-> Conductor attachment: reward valid support-wire pair without merging classes
    M_att = np.zeros((K, K), dtype=np.float32)
    for sup_c in (S_TOWER, S_UPOLE):
        for wir_c in (S_COND, S_GUARD, S_CONN):
            M_att[sup_c, wir_c] = -0.25
            M_att[wir_c, sup_c] = -0.25

    # 4. Insulator <-> Conductor / Support
    M_ins = np.zeros((K, K), dtype=np.float32)
    for nbr_c in (S_COND, S_GUARD, S_TOWER, S_UPOLE):
        M_ins[S_CONN, nbr_c] = -0.25
        M_ins[nbr_c, S_CONN] = -0.25

    return {
        TOPO_SAME_CATENARY: M_cat,
        TOPO_SAME_SUPPORT: M_sup,
        TOPO_SUPPORT_CONDUCTOR: M_att,
        TOPO_INSULATOR_CONDUCTOR: M_ins,
    }


def compute_unary_potentials(
    graph: SuperpointGraph,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute (S, K) uncalibrated unary energy potentials psi_u(y_i) = -log(score_i).

    Note: Neural inputs are explicitly uncalibrated softmax scores; these unary
    terms represent structured evidence energies, NOT calibrated posteriors.
    """
    S = graph.n_superpoints
    K = N_CRF_STATES
    scores = np.full((S, K), 1e-4, dtype=np.float32)
    if S == 0:
        return np.zeros((0, K), dtype=np.float32)

    dales = graph.sp_dales_mean
    gn = graph.sp_gridnet_mean
    hag = graph.sp_hag_mean
    gfrac = graph.sp_ground_frac

    use_struct = bool(cfg.get("use_structural_cues", True))
    use_veg = bool(cfg.get("use_vegetation_cues", True))

    # Base uncalibrated neural evidence (DALES primary + GridNet electrical/road specialist)
    p_ground = np.maximum(dales[:, 0], gfrac)
    p_veg = dales[:, 1].copy()
    p_bldg = dales[:, 7].copy()
    p_road = np.where(hag <= 0.6, gn[:, 8], 0.0)
    p_guard = gn[:, 2].copy()
    p_cond = np.maximum(dales[:, 4], gn[:, 1])
    p_tower = gn[:, 0].copy()
    p_conn = gn[:, 3].copy()
    p_upole = dales[:, 6].copy()
    p_lpole = np.zeros(S, dtype=np.float32)
    p_unclass = np.clip(dales[:, 2] + dales[:, 3] + dales[:, 5], 0.02, 0.85)

    # Guard against low-HAG ground-as-building false positives
    low_hag_bldg = hag < float(cfg["building_min_hag_m"])
    p_bldg = np.where(low_hag_bldg, p_bldg * 0.20, p_bldg)

    # Stage E: Soft superpoint vegetation evidence + planar-roof verification (eliminates building-on-tree blobs)
    if use_veg:
        ve = graph.veg_evidence
        v_score = ve.veg_evidence_score
        # Boost vegetation where scattering/roughness/visible cues agree & not strongly planar
        veg_boost = 0.45 * v_score * np.where(hag >= 0.3, 1.0, 0.3)
        p_veg = np.clip(p_veg + veg_boost, 0.0, 1.6)
        # Strongly attenuate building false positives on rough/scattered/non-planar tree crowns
        crown_like = (
            ((ve.pca_scattering >= 0.10) & (ve.pca_planarity < 0.55))
            | ((ve.z_roughness >= 0.35) & (ve.pca_planarity < 0.50))
            | ((v_score >= 0.48) & (ve.pca_planarity < 0.52))
        )
        p_bldg = np.where(crown_like, p_bldg * 0.12, p_bldg)

        # Component-level planar roof verification: suppress isolated non-planar 1-5 voxel building blobs
        bldg_cand = (p_bldg >= 0.35) & (hag >= float(cfg["building_min_hag_m"]))
        if np.any(bldg_cand) and graph.spatial_edges.shape[0] > 0:
            parent = np.arange(S, dtype=np.int32)
            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            u_e = graph.spatial_edges[:, 0]
            v_e = graph.spatial_edges[:, 1]
            both_b = bldg_cand[u_e] & bldg_cand[v_e]
            for a, b in zip(u_e[both_b], v_e[both_b]):
                ra, rb = _find(int(a)), _find(int(b))
                if ra != rb:
                    parent[rb] = ra
            cand_idx = np.flatnonzero(bldg_cand)
            comp_members: dict[int, list[int]] = {}
            for idx_c in cand_idx:
                r = _find(int(idx_c))
                comp_members.setdefault(r, []).append(int(idx_c))
            for members in comp_members.values():
                m_arr = np.array(members, dtype=np.int32)
                mean_plan = float(np.mean(ve.pca_planarity[m_arr]))
                mean_scat = float(np.mean(ve.pca_scattering[m_arr]))
                # Reject tiny isolated blobs (< 4 superpoints) or rough/scattered non-roof blobs
                if (m_arr.size < 4 and mean_plan < 0.55) or (mean_plan < 0.38 and mean_scat > 0.08):
                    p_bldg[m_arr] *= 0.12
                    p_veg[m_arr] = np.maximum(p_veg[m_arr], 0.45 * v_score[m_arr])

    # Stage A/B/C: Structural asset evidence (support instances & evidence-gated catenaries)
    if use_struct:
        has_cond = (graph.sp_curve_id > 0) & (graph.sp_wire_asprs == int(ASPRSClass.WIRE_CONDUCTOR))
        has_guard = (graph.sp_curve_id > 0) & (graph.sp_wire_asprs == int(ASPRSClass.WIRE_GUARD))
        p_cond = np.where(has_cond, np.maximum(p_cond, 0.55 + 0.65 * graph.sp_wire_score), p_cond)
        p_guard = np.where(has_guard, np.maximum(p_guard, 0.55 + 0.65 * graph.sp_wire_score), p_guard)

        is_tower = graph.sp_support_asset_type == int(AssetType.TRANSMISSION_TOWER)
        is_upole = graph.sp_support_asset_type == int(AssetType.UTILITY_POLE)
        is_lpole = graph.sp_support_asset_type == int(AssetType.LIGHT_POLE)
        p_tower = np.where(is_tower, np.maximum(p_tower, 0.60 + 0.65 * graph.sp_support_score), p_tower)
        p_upole = np.where(is_upole, np.maximum(p_upole, 0.58 + 0.65 * graph.sp_support_score), p_upole)
        p_lpole = np.where(is_lpole, np.maximum(p_lpole, 0.58 + 0.65 * graph.sp_support_score), p_lpole)

    # Strong ground lock when PDAL SMRF+CSF ground fraction is overwhelming
    g_lock = gfrac >= float(cfg["ground_lock_fraction"])
    p_ground = np.where(g_lock, np.maximum(p_ground, 1.35), p_ground)

    scores[:, S_UNCLASS] = np.clip(p_unclass, 1e-4, 2.0)
    scores[:, S_GROUND] = np.clip(p_ground, 1e-4, 2.0)
    scores[:, S_VEG] = np.clip(p_veg, 1e-4, 2.0)
    scores[:, S_BLDG] = np.clip(p_bldg, 1e-4, 2.0)
    scores[:, S_ROAD] = np.clip(p_road, 1e-4, 2.0)
    scores[:, S_GUARD] = np.clip(p_guard, 1e-4, 2.0)
    scores[:, S_COND] = np.clip(p_cond, 1e-4, 2.0)
    scores[:, S_TOWER] = np.clip(p_tower, 1e-4, 2.0)
    scores[:, S_CONN] = np.clip(p_conn, 1e-4, 2.0)
    scores[:, S_UPOLE] = np.clip(p_upole, 1e-4, 2.0)
    scores[:, S_LPOLE] = np.clip(p_lpole, 1e-4, 2.0)

    # Normalize into pseudo-probabilities and take negative log for unary energy
    row_sum = np.sum(scores, axis=1, keepdims=True)
    probs = np.clip(scores / np.maximum(row_sum, 1e-9), 1e-6, 1.0)
    unary = (-np.log(probs)).astype(np.float32)
    return unary


def _compute_mean_field_energy(
    Q: np.ndarray,
    unary: np.ndarray,
    spatial_edges: np.ndarray,
    spatial_weights: np.ndarray,
    M_spatial: np.ndarray,
    lambda_spatial: float,
    topology_edges: np.ndarray,
    topology_types: np.ndarray,
    topology_weights: np.ndarray,
    M_topo: Mapping[int, np.ndarray],
    lambda_topo: float,
) -> float:
    """Evaluate variational free energy F(Q) = E_Q[E(y)] + sum Q log Q."""
    e_unary = float(np.sum(Q * unary))
    entropy = float(np.sum(Q * np.log(np.clip(Q, 1e-9, 1.0))))
    e_pair = 0.0

    if spatial_edges.shape[0] > 0 and lambda_spatial > 0.0:
        u = spatial_edges[:, 0]
        v = spatial_edges[:, 1]
        qv_m = Q[v] @ M_spatial.T
        e_pair += lambda_spatial * float(np.sum(spatial_weights * np.sum(Q[u] * qv_m, axis=1)))

    if topology_edges.shape[0] > 0 and lambda_topo > 0.0:
        for etype, M_mat in M_topo.items():
            mask = topology_types == etype
            if not np.any(mask):
                continue
            u = topology_edges[mask, 0]
            v = topology_edges[mask, 1]
            w = topology_weights[mask]
            qv_m = Q[v] @ M_mat.T
            e_pair += lambda_topo * float(np.sum(w * np.sum(Q[u] * qv_m, axis=1)))

    return e_unary + e_pair + entropy


def solve_superpoint_graph_crf(
    graph: SuperpointGraph,
    hag: np.ndarray,
    config: Optional[Mapping[str, Any]] = None,
) -> GraphCRFResult:
    """Run Stage D sparse mean-field CRF/MRF optimization and restore to all N points.

    Preserves exact point ordering `0..N-1` and tiers vegetation into ASPRS 3/4/5
    using per-point HAG.
    """
    cfg = dict(DEFAULT_CRF_CONFIG)
    if config:
        cfg.update(config)

    S = graph.n_superpoints
    N = graph.n_points
    K = N_CRF_STATES

    if S == 0 or N == 0:
        return GraphCRFResult(
            sp_labels=np.zeros(0, dtype=np.int32),
            sp_marginals=np.zeros((0, K), dtype=np.float32),
            point_asprs_class=np.zeros(0, dtype=np.uint8),
            point_asset_type=np.zeros(0, dtype=np.uint8),
            point_object_id=np.zeros(0, dtype=np.uint32),
            point_confidence=np.zeros(0, dtype=np.float32),
            point_source=np.zeros(0, dtype=np.uint8),
            energy_history=[],
            converged=True,
            n_iterations=0,
            max_final_delta=0.0,
            diagnostics={"empty": True},
        )

    unary = compute_unary_potentials(graph, cfg)

    # Initialize Q from unary softmax
    logits = -unary
    logits -= np.max(logits, axis=1, keepdims=True)
    Q = np.exp(logits).astype(np.float32)
    Q /= np.maximum(np.sum(Q, axis=1, keepdims=True), 1e-9)

    use_graph = bool(cfg.get("use_graph_inference", True))
    lam_s = float(cfg["lambda_spatial"]) if use_graph else 0.0
    lam_t = float(cfg["lambda_topology"]) if use_graph else 0.0
    max_iters = int(cfg["max_iters"]) if use_graph else 0
    tol = float(cfg["tol"])
    damping = float(cfg["damping"])

    M_spatial = build_spatial_compatibility_matrix()
    M_topo = build_topology_compatibility_matrices()

    energy_history: list[float] = []
    converged = not use_graph
    n_iters = 0
    max_delta = 0.0

    if use_graph:
        energy_history.append(
            _compute_mean_field_energy(
                Q,
                unary,
                graph.spatial_edges,
                graph.spatial_weights,
                M_spatial,
                lam_s,
                graph.topology_edges,
                graph.topology_types,
                graph.topology_weights,
                M_topo,
                lam_t,
            )
        )

        # Pre-slice topology edges by type for fast vectorized message passing
        topo_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if graph.topology_edges.shape[0] > 0 and lam_t > 0.0:
            for etype, M_mat in M_topo.items():
                m = graph.topology_types == etype
                if np.any(m):
                    topo_slices.append(
                        (
                            graph.topology_edges[m, 0],
                            graph.topology_edges[m, 1],
                            graph.topology_weights[m][:, None],
                            M_mat,
                        )
                    )

        sp_u = graph.spatial_edges[:, 0] if graph.spatial_edges.shape[0] > 0 else np.zeros(0, dtype=np.int32)
        sp_v = graph.spatial_edges[:, 1] if graph.spatial_edges.shape[0] > 0 else np.zeros(0, dtype=np.int32)
        sp_w = graph.spatial_weights[:, None] if graph.spatial_edges.shape[0] > 0 else np.zeros((0, 1), dtype=np.float32)

        for it in range(1, max_iters + 1):
            n_iters = it
            msg = np.zeros((S, K), dtype=np.float32)

            if sp_u.size > 0 and lam_s > 0.0:
                m_uv = (Q[sp_v] @ M_spatial.T) * sp_w * lam_s
                m_vu = (Q[sp_u] @ M_spatial) * sp_w * lam_s
                np.add.at(msg, sp_u, m_uv)
                np.add.at(msg, sp_v, m_vu)

            for tu, tv, tw, M_mat in topo_slices:
                m_uv = (Q[tv] @ M_mat.T) * tw * lam_t
                m_vu = (Q[tu] @ M_mat) * tw * lam_t
                np.add.at(msg, tu, m_uv)
                np.add.at(msg, tv, m_vu)

            neg_e = -(unary + msg)
            neg_e -= np.max(neg_e, axis=1, keepdims=True)
            Q_new = np.exp(neg_e).astype(np.float32)
            Q_new /= np.maximum(np.sum(Q_new, axis=1, keepdims=True), 1e-9)

            Q_next = (damping * Q_new + (1.0 - damping) * Q).astype(np.float32)
            max_delta = float(np.max(np.abs(Q_next - Q)))
            Q = Q_next

            energy_history.append(
                _compute_mean_field_energy(
                    Q,
                    unary,
                    graph.spatial_edges,
                    graph.spatial_weights,
                    M_spatial,
                    lam_s,
                    graph.topology_edges,
                    graph.topology_types,
                    graph.topology_weights,
                    M_topo,
                    lam_t,
                )
            )
            if max_delta < tol:
                converged = True
                break

    sp_labels = np.argmax(Q, axis=1).astype(np.int32)
    sp_conf = np.max(Q, axis=1).astype(np.float32)

    # Restore superpoint MAP states back to all N original points (exact ordinal alignment)
    pt_sp = graph.point_to_sp
    pt_state = sp_labels[pt_sp]
    pt_asprs = STATE_TO_ASPRS[pt_state].copy()
    pt_asset_type = STATE_TO_ASSET_TYPE[pt_state].copy()
    pt_conf = sp_conf[pt_sp].copy()
    pt_obj_id = np.zeros(N, dtype=np.uint32)

    # Carry stable object_id onto validated supports and catenary curves
    sup_mask = (pt_state == S_TOWER) | (pt_state == S_UPOLE) | (pt_state == S_LPOLE)
    pt_obj_id[sup_mask] = graph.sp_support_object_id[pt_sp[sup_mask]]

    wire_mask = (pt_state == S_COND) | (pt_state == S_GUARD)
    wire_cids = graph.sp_curve_id[pt_sp[wire_mask]]
    pt_obj_id[wire_mask] = np.where(wire_cids > 0, (100000 + wire_cids).astype(np.uint32), 0)

    # Tier vegetation into Low (3), Medium (4), High (5) using per-point HAG
    hag_arr = np.asarray(hag, dtype=np.float64)
    veg_mask = pt_state == S_VEG
    if np.any(veg_mask):
        hv = hag_arr[veg_mask]
        low_thr = float(cfg["low_veg_max_hag_m"])
        med_thr = float(cfg["med_veg_max_hag_m"])
        tiered = np.full(int(np.sum(veg_mask)), int(ASPRSClass.HIGH_VEGETATION), dtype=np.uint8)
        tiered[np.isfinite(hv) & (hv < med_thr)] = int(ASPRSClass.MEDIUM_VEGETATION)
        tiered[np.isfinite(hv) & (hv < low_thr)] = int(ASPRSClass.LOW_VEGETATION)
        pt_asprs[veg_mask] = tiered

    pt_source = np.full(N, int(ClassificationSource.FUSION_RESOLVER), dtype=np.uint8)
    pt_source[pt_state == S_GROUND] = int(ClassificationSource.GROUND_FILTER)
    pt_source[sup_mask & (pt_obj_id > 0)] = int(ClassificationSource.GEOMETRY_SUPPORT)
    pt_source[wire_mask & (pt_obj_id > 0)] = int(ClassificationSource.GEOMETRY_WIRE)

    return GraphCRFResult(
        sp_labels=sp_labels,
        sp_marginals=Q,
        point_asprs_class=pt_asprs,
        point_asset_type=pt_asset_type,
        point_object_id=pt_obj_id,
        point_confidence=pt_conf,
        point_source=pt_source,
        energy_history=energy_history,
        converged=converged,
        n_iterations=n_iters,
        max_final_delta=max_delta,
        diagnostics={
            "calibration_status": "uncalibrated_variational_beliefs_no_supervised_calibration",
            "use_structural_cues": bool(cfg.get("use_structural_cues", True)),
            "use_vegetation_cues": bool(cfg.get("use_vegetation_cues", True)),
            "use_graph_inference": use_graph,
            "n_superpoints": S,
            "n_iterations": n_iters,
            "converged": converged,
            "max_final_delta": max_delta,
            "initial_energy": energy_history[0] if energy_history else None,
            "final_energy": energy_history[-1] if energy_history else None,
        },
    )


def compute_class_transition_matrix(
    baseline_asprs: np.ndarray,
    refined_asprs: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Compute square class-transition matrix T[i, j] = count(baseline==c_i & refined==c_j)."""
    base = np.asarray(baseline_asprs, dtype=np.int32)
    ref = np.asarray(refined_asprs, dtype=np.int32)
    classes = sorted(set(int(x) for x in np.unique(base)) | set(int(x) for x in np.unique(ref)))
    k = len(classes)
    c_to_i = {c: idx for idx, c in enumerate(classes)}
    mat = np.zeros((k, k), dtype=np.int64)
    if base.size == 0:
        return classes, mat

    # Vectorized index mapping via searchsorted
    cls_arr = np.array(classes, dtype=np.int32)
    bi = np.searchsorted(cls_arr, base)
    ri = np.searchsorted(cls_arr, ref)
    flat = bi * k + ri
    counts = np.bincount(flat, minlength=k * k)
    mat[:] = counts.reshape(k, k)
    return classes, mat


def save_class_transition_matrix_csv(
    path: str | Path,
    baseline_asprs: np.ndarray,
    refined_asprs: np.ndarray,
) -> Path:
    """Save class-transition matrix to `class_transition_matrix.csv`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    classes, mat = compute_class_transition_matrix(baseline_asprs, refined_asprs)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["baseline_to_refined"] + [f"ASPRS_{c}" for c in classes])
        for idx, c in enumerate(classes):
            writer.writerow([f"ASPRS_{c}"] + [int(v) for v in mat[idx]])
    return out


def save_graph_refinement_report_json(
    path: str | Path,
    result: GraphCRFResult,
    graph: SuperpointGraph,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save Stage D graph refinement metrics & calibration honesty note to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    uniq, cnts = np.unique(result.point_asprs_class, return_counts=True)
    payload: dict[str, Any] = {
        "schema": "sptinvisualizer_v8_5_graph_refinement_report",
        "calibration_disclosure": (
            "DALES SPT and GridNet-HD inputs are uncalibrated softmax scores. "
            "No ground-truth reference labels exist for this dataset; variational "
            "beliefs are uncalibrated structural evidence scores."
        ),
        "graph_diagnostics": graph.diagnostics,
        "crf_diagnostics": result.diagnostics,
        "energy_history": [round(float(e), 4) for e in result.energy_history],
        "asprs_class_counts": {str(int(c)): int(n) for c, n in zip(uniq, cnts)},
    }
    if extra:
        payload.update(extra)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
