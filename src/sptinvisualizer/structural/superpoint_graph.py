"""Stage D.1: Compact sparse superpoint graph construction (SPTinVisualizer v8.5).

Builds a memory-bounded voxel superpoint partition over N points and constructs
two explicitly separated sparse edge sets:
1. Spatial Adjacency edges (26-neighbor occupied voxel graph, weighted by
   spatial & geometric affinity).
2. Asset Topology edges (same-catenary longitudinal edges, same-support
   structural continuity edges, support-conductor attachment edges, and
   insulator-conductor edges).

Memory contract:
- Zero dense N x N or S x S matrices.
- All indices use int32/uint8/float32; safe for 8M+ points in ~12.7 GB Colab RAM.
- Exact original point ordinals 0..N-1 are preserved via `point_to_sp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .catenary_corridor import CatenaryCorridorResult
from .pcgrid_topology import _pack_3d_cells
from .support_instances import SupportRefinementResult
from .vegetation_evidence import (
    VegetationEvidenceResult,
    compute_superpoint_vegetation_evidence,
)

# Asset topology edge type codes (uint8)
TOPO_SAME_CATENARY: int = 1
TOPO_SAME_SUPPORT: int = 2
TOPO_SUPPORT_CONDUCTOR: int = 3
TOPO_INSULATOR_CONDUCTOR: int = 4


@dataclass
class SuperpointGraph:
    """Sparse superpoint graph with separate spatial and asset-topology edges."""

    n_points: int
    n_superpoints: int
    point_to_sp: np.ndarray                 # (N,) int32 in [0, S-1]
    sp_centroids: np.ndarray                # (S, 3) float32
    sp_counts: np.ndarray                   # (S,) int32
    sp_hag_mean: np.ndarray                 # (S,) float32
    sp_hag_std: np.ndarray                  # (S,) float32
    sp_ground_frac: np.ndarray              # (S,) float32
    sp_dales_mean: np.ndarray               # (S, 8) float32 (uncalibrated scores)
    sp_gridnet_mean: np.ndarray             # (S, 11) float32 (uncalibrated scores)
    veg_evidence: VegetationEvidenceResult
    # Structural asset summaries per superpoint
    sp_support_object_id: np.ndarray        # (S,) uint32
    sp_support_asset_type: np.ndarray       # (S,) uint8
    sp_support_score: np.ndarray            # (S,) float32
    sp_curve_id: np.ndarray                 # (S,) int32
    sp_wire_asprs: np.ndarray               # (S,) uint8
    sp_wire_score: np.ndarray               # (S,) float32
    # Separated sparse edge sets
    spatial_edges: np.ndarray               # (E_s, 2) int32 (u < v)
    spatial_weights: np.ndarray             # (E_s,) float32
    topology_edges: np.ndarray              # (E_t, 2) int32 (u < v)
    topology_types: np.ndarray              # (E_t,) uint8
    topology_weights: np.ndarray            # (E_t,) float32
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_SP_GRAPH_CONFIG: dict[str, Any] = {
    "voxel_size_m": 1.25,
    "spatial_sigma_dist_m": 2.0,
    "spatial_sigma_hag_m": 1.5,
    "support_wire_attach_dist_m": 3.5,
    "insulator_prob_threshold": 0.35,
    "chunk_size": 500_000,
}


def _aggregate_prob_matrix(
    probs: Optional[np.ndarray],
    n_cols: int,
    sp_ids: np.ndarray,
    n_sp: int,
    sp_counts: np.ndarray,
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Chunked O(N) mean aggregation of an (N, C) probability array onto S superpoints."""
    out = np.zeros((n_sp, n_cols), dtype=np.float32)
    if probs is None or sp_ids.size == 0:
        return out
    n_pts = int(sp_ids.size)
    accum = np.zeros((n_sp, n_cols), dtype=np.float64)
    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        sp_c = sp_ids[start:end]
        p_c = np.asarray(probs[start:end], dtype=np.float64)
        for col in range(n_cols):
            accum[:, col] += np.bincount(sp_c, weights=p_c[:, col], minlength=n_sp)
    safe_cnt = np.maximum(sp_counts.astype(np.float64), 1.0)[:, None]
    out[:] = (accum / safe_cnt).astype(np.float32)
    return out


def _dominant_nonzero_id(
    values: np.ndarray,
    sp_ids: np.ndarray,
    n_sp: int,
    min_fraction: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Return dominant nonzero ID per superpoint and its point fraction."""
    dom_id = np.zeros(n_sp, dtype=np.int64)
    dom_frac = np.zeros(n_sp, dtype=np.float32)
    nz_mask = values > 0
    if not np.any(nz_mask):
        return dom_id, dom_frac

    sp_nz = sp_ids[nz_mask]
    val_nz = values[nz_mask].astype(np.int64)
    sp_counts = np.bincount(sp_ids, minlength=n_sp)

    # Sort by (sp_id, val) to count runs in pure NumPy
    order = np.lexsort((val_nz, sp_nz))
    sp_s = sp_nz[order]
    val_s = val_nz[order]

    change = np.empty(sp_s.size + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = (sp_s[1:] != sp_s[:-1]) | (val_s[1:] != val_s[:-1])
    run_starts = np.flatnonzero(change[:-1])
    run_ends = np.flatnonzero(change[1:]) + 1
    run_lens = run_ends - run_starts
    run_sps = sp_s[run_starts]
    run_vals = val_s[run_starts]

    # For each superpoint, pick the run with the maximum length
    best_len = np.zeros(n_sp, dtype=np.int64)
    for sp, val, rlen in zip(run_sps, run_vals, run_lens):
        if rlen > best_len[sp]:
            best_len[sp] = rlen
            dom_id[sp] = val

    frac = best_len / np.maximum(sp_counts, 1)
    keep = frac >= min_fraction
    dom_id = np.where(keep, dom_id, 0)
    dom_frac = np.where(keep, frac, 0.0).astype(np.float32)
    return dom_id, dom_frac


def build_superpoint_graph(
    xyz: np.ndarray,
    hag: np.ndarray,
    ground_mask: Optional[np.ndarray] = None,
    dales_probs: Optional[np.ndarray] = None,
    gridnet_probs: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    return_number: Optional[np.ndarray] = None,
    number_of_returns: Optional[np.ndarray] = None,
    support_result: Optional[SupportRefinementResult] = None,
    catenary_result: Optional[CatenaryCorridorResult] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> SuperpointGraph:
    """Construct compact sparse superpoint graph with spatial & asset-topology edges."""
    cfg = dict(DEFAULT_SP_GRAPH_CONFIG)
    if config:
        cfg.update(config)

    n_pts = int(xyz.shape[0])
    vsize = float(cfg["voxel_size_m"])
    chunk_size = int(cfg["chunk_size"])

    if n_pts == 0:
        empty_veg = compute_superpoint_vegetation_evidence(
            np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32), 0
        )
        return SuperpointGraph(
            n_points=0,
            n_superpoints=0,
            point_to_sp=np.zeros(0, dtype=np.int32),
            sp_centroids=np.zeros((0, 3), dtype=np.float32),
            sp_counts=np.zeros(0, dtype=np.int32),
            sp_hag_mean=np.zeros(0, dtype=np.float32),
            sp_hag_std=np.zeros(0, dtype=np.float32),
            sp_ground_frac=np.zeros(0, dtype=np.float32),
            sp_dales_mean=np.zeros((0, 8), dtype=np.float32),
            sp_gridnet_mean=np.zeros((0, 11), dtype=np.float32),
            veg_evidence=empty_veg,
            sp_support_object_id=np.zeros(0, dtype=np.uint32),
            sp_support_asset_type=np.zeros(0, dtype=np.uint8),
            sp_support_score=np.zeros(0, dtype=np.float32),
            sp_curve_id=np.zeros(0, dtype=np.int32),
            sp_wire_asprs=np.zeros(0, dtype=np.uint8),
            sp_wire_score=np.zeros(0, dtype=np.float32),
            spatial_edges=np.zeros((0, 2), dtype=np.int32),
            spatial_weights=np.zeros(0, dtype=np.float32),
            topology_edges=np.zeros((0, 2), dtype=np.int32),
            topology_types=np.zeros(0, dtype=np.uint8),
            topology_weights=np.zeros(0, dtype=np.float32),
            diagnostics={"empty": True},
        )

    # 1. Voxel superpoint partition in O(N)
    origin = np.min(xyz, axis=0).astype(np.float64)
    ix = np.floor((xyz[:, 0] - origin[0]) / vsize).astype(np.int32)
    iy = np.floor((xyz[:, 1] - origin[1]) / vsize).astype(np.int32)
    iz = np.floor((xyz[:, 2] - origin[2]) / vsize).astype(np.int32)
    keys = _pack_3d_cells(ix, iy, iz)

    uniq_keys, point_to_sp, counts = np.unique(keys, return_inverse=True, return_counts=True)
    point_to_sp = point_to_sp.astype(np.int32)
    sp_counts = counts.astype(np.int32)
    n_sp = int(uniq_keys.size)
    safe_cnt = np.maximum(sp_counts.astype(np.float64), 1.0)

    # 2. Centroids (shifted for precision then restored)
    sp_centroids = np.empty((n_sp, 3), dtype=np.float32)
    for ax in range(3):
        rel = xyz[:, ax].astype(np.float64) - origin[ax]
        sp_centroids[:, ax] = (
            (np.bincount(point_to_sp, weights=rel, minlength=n_sp) / safe_cnt) + origin[ax]
        ).astype(np.float32)

    # 3. HAG mean/std & ground fraction
    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_valid = np.isfinite(hag_arr)
    sp_hag_mean = np.zeros(n_sp, dtype=np.float32)
    sp_hag_std = np.zeros(n_sp, dtype=np.float32)
    if np.any(hag_valid):
        sp_h = point_to_sp[hag_valid]
        hv = hag_arr[hag_valid]
        h_cnt = np.bincount(sp_h, minlength=n_sp).astype(np.float64)
        h_safe = np.maximum(h_cnt, 1.0)
        hm = np.bincount(sp_h, weights=hv, minlength=n_sp) / h_safe
        dh = hv - hm[sp_h]
        hv_var = np.bincount(sp_h, weights=dh * dh, minlength=n_sp) / h_safe
        sp_hag_mean = np.where(h_cnt > 0, hm, 0.0).astype(np.float32)
        sp_hag_std = np.where(h_cnt > 1, np.sqrt(np.maximum(hv_var, 0.0)), 0.0).astype(np.float32)

    if ground_mask is not None:
        gm = np.asarray(ground_mask, dtype=np.float64)
        sp_ground_frac = (np.bincount(point_to_sp, weights=gm, minlength=n_sp) / safe_cnt).astype(np.float32)
    else:
        sp_ground_frac = np.zeros(n_sp, dtype=np.float32)

    # 4. Chunked uncalibrated neural probability aggregation
    sp_dales_mean = _aggregate_prob_matrix(dales_probs, 8, point_to_sp, n_sp, sp_counts, chunk_size)
    sp_gridnet_mean = _aggregate_prob_matrix(gridnet_probs, 11, point_to_sp, n_sp, sp_counts, chunk_size)

    # 5. Stage E superpoint vegetation evidence
    veg_ev = compute_superpoint_vegetation_evidence(
        xyz=xyz,
        superpoint_ids=point_to_sp,
        n_superpoints=n_sp,
        hag=hag_arr,
        rgb=rgb,
        return_number=return_number,
        number_of_returns=number_of_returns,
    )

    # 6. Structural asset summaries per superpoint
    if support_result is not None:
        dom_oid, _ = _dominant_nonzero_id(support_result.object_id_per_point, point_to_sp, n_sp, min_fraction=0.20)
        sp_support_oid = dom_oid.astype(np.uint32)
        oid_to_atype = {a.object_id: a.asset_type for a in support_result.assets}
        sp_support_atype = np.array([oid_to_atype.get(int(o), 0) for o in sp_support_oid], dtype=np.uint8)
        sp_support_score = (
            np.bincount(
                point_to_sp,
                weights=support_result.support_score_per_point.astype(np.float64),
                minlength=n_sp,
            )
            / safe_cnt
        ).astype(np.float32)
    else:
        sp_support_oid = np.zeros(n_sp, dtype=np.uint32)
        sp_support_atype = np.zeros(n_sp, dtype=np.uint8)
        sp_support_score = np.zeros(n_sp, dtype=np.float32)

    if catenary_result is not None:
        dom_cid, _ = _dominant_nonzero_id(catenary_result.curve_id_per_point, point_to_sp, n_sp, min_fraction=0.15)
        sp_curve_id = dom_cid.astype(np.int32)
        cid_to_asprs = {c.curve_id: c.asprs_class for c in catenary_result.curves}
        sp_wire_asprs = np.array([cid_to_asprs.get(int(c), 0) for c in sp_curve_id], dtype=np.uint8)
        sp_wire_score = (
            np.bincount(
                point_to_sp,
                weights=catenary_result.wire_evidence_score.astype(np.float64),
                minlength=n_sp,
            )
            / safe_cnt
        ).astype(np.float32)
    else:
        sp_curve_id = np.zeros(n_sp, dtype=np.int32)
        sp_wire_asprs = np.zeros(n_sp, dtype=np.uint8)
        sp_wire_score = np.zeros(n_sp, dtype=np.float32)

    # 7. Sparse Spatial Adjacency edges (26-neighbor voxel hash lookup, undirected u < v)
    bias = 1 << 20
    ux = ((uniq_keys >> 42) & 0x1FFFFF).astype(np.int32) - bias
    uy = ((uniq_keys >> 21) & 0x1FFFFF).astype(np.int32) - bias
    uz = (uniq_keys & 0x1FFFFF).astype(np.int32) - bias
    # Vectorized 13-offset undirected 26-neighbor lookup via sorted uniq_keys (O(S log S), no Python loop)
    pos_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx > 0) or (dx == 0 and dy > 0) or (dx == 0 and dy == 0 and dz > 0)
    ]

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    all_idx = np.arange(n_sp, dtype=np.int32)
    for dx, dy, dz in pos_offsets:
        nbr_keys = _pack_3d_cells(ux + dx, uy + dy, uz + dz)
        pos = np.searchsorted(uniq_keys, nbr_keys)
        in_bounds = pos < n_sp
        hit = np.zeros(n_sp, dtype=bool)
        hit[in_bounds] = uniq_keys[pos[in_bounds]] == nbr_keys[in_bounds]
        if np.any(hit):
            u_h = all_idx[hit]
            v_h = pos[hit].astype(np.int32)
            u_chunks.append(np.minimum(u_h, v_h))
            v_chunks.append(np.maximum(u_h, v_h))

    if u_chunks:
        spatial_edges = np.column_stack([np.concatenate(u_chunks), np.concatenate(v_chunks)])
        diff = sp_centroids[spatial_edges[:, 0]] - sp_centroids[spatial_edges[:, 1]]
        d2 = np.sum(diff * diff, axis=1)
        dh = sp_hag_mean[spatial_edges[:, 0]] - sp_hag_mean[spatial_edges[:, 1]]
        sig_d = float(cfg["spatial_sigma_dist_m"])
        sig_h = float(cfg["spatial_sigma_hag_m"])
        spatial_weights = np.exp(-0.5 * d2 / (sig_d * sig_d) - 0.5 * (dh * dh) / (sig_h * sig_h)).astype(
            np.float32
        )
    else:
        spatial_edges = np.zeros((0, 2), dtype=np.int32)
        spatial_weights = np.zeros(0, dtype=np.float32)

    # 8. Separate Asset Topology edges (explicitly distinct from spatial adjacency!)
    t_u: list[int] = []
    t_v: list[int] = []
    t_type: list[int] = []
    t_w: list[float] = []
    seen_topo: set[tuple[int, int, int]] = set()

    def _add_topo(u_idx: int, v_idx: int, etype: int, weight: float) -> None:
        if u_idx == v_idx:
            return
        a, b = (u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx)
        key = (a, b, etype)
        if key not in seen_topo:
            seen_topo.add(key)
            t_u.append(a)
            t_v.append(b)
            t_type.append(etype)
            t_w.append(weight)

    # 8a. Same-catenary chain edges (sorted along curve direction)
    if catenary_result is not None and catenary_result.curves:
        curve_map = {c.curve_id: c for c in catenary_result.curves}
        for cid, cmodel in curve_map.items():
            members = np.flatnonzero(sp_curve_id == cid)
            if members.size < 2:
                continue
            ox, oy = cmodel.origin_xy
            ux_c, uy_c = cmodel.unit_dir_xy
            s_vals = (
                (sp_centroids[members, 0] - ox) * ux_c
                + (sp_centroids[members, 1] - oy) * uy_c
            )
            order = np.argsort(s_vals)
            m_sorted = members[order]
            for idx in range(m_sorted.size - 1):
                _add_topo(int(m_sorted[idx]), int(m_sorted[idx + 1]), TOPO_SAME_CATENARY, 1.0)

    # 8b. Same-support vertical/structural continuity edges
    if support_result is not None and support_result.assets:
        for asset in support_result.assets:
            members = np.flatnonzero(sp_support_oid == asset.object_id)
            if members.size < 2:
                continue
            order = np.argsort(sp_centroids[members, 2])
            m_sorted = members[order]
            for idx in range(m_sorted.size - 1):
                _add_topo(int(m_sorted[idx]), int(m_sorted[idx + 1]), TOPO_SAME_SUPPORT, 1.0)

    # 8c. Support <-> Conductor attachment edges (near upper support & curve endpoints)
    if spatial_edges.shape[0] > 0:
        u_arr = spatial_edges[:, 0]
        v_arr = spatial_edges[:, 1]
        is_sup_u = sp_support_oid[u_arr] > 0
        is_sup_v = sp_support_oid[v_arr] > 0
        is_wir_u = sp_curve_id[u_arr] > 0
        is_wir_v = sp_curve_id[v_arr] > 0
        attach_mask = (is_sup_u & is_wir_v) | (is_sup_v & is_wir_u)
        for idx in np.flatnonzero(attach_mask):
            _add_topo(int(u_arr[idx]), int(v_arr[idx]), TOPO_SUPPORT_CONDUCTOR, 0.85)

        # 8d. Insulator <-> Conductor / Support edges
        ins_thr = float(cfg["insulator_prob_threshold"])
        is_ins_u = sp_gridnet_mean[u_arr, 3] >= ins_thr
        is_ins_v = sp_gridnet_mean[v_arr, 3] >= ins_thr
        ins_mask = (is_ins_u & (is_wir_v | is_sup_v)) | (is_ins_v & (is_wir_u | is_sup_u))
        for idx in np.flatnonzero(ins_mask):
            _add_topo(int(u_arr[idx]), int(v_arr[idx]), TOPO_INSULATOR_CONDUCTOR, 0.80)

    if t_u:
        topology_edges = np.column_stack(
            [np.array(t_u, dtype=np.int32), np.array(t_v, dtype=np.int32)]
        )
        topology_types = np.array(t_type, dtype=np.uint8)
        topology_weights = np.array(t_w, dtype=np.float32)
    else:
        topology_edges = np.zeros((0, 2), dtype=np.int32)
        topology_types = np.zeros(0, dtype=np.uint8)
        topology_weights = np.zeros(0, dtype=np.float32)

    return SuperpointGraph(
        n_points=n_pts,
        n_superpoints=n_sp,
        point_to_sp=point_to_sp,
        sp_centroids=sp_centroids,
        sp_counts=sp_counts,
        sp_hag_mean=sp_hag_mean,
        sp_hag_std=sp_hag_std,
        sp_ground_frac=sp_ground_frac,
        sp_dales_mean=sp_dales_mean,
        sp_gridnet_mean=sp_gridnet_mean,
        veg_evidence=veg_ev,
        sp_support_object_id=sp_support_oid,
        sp_support_asset_type=sp_support_atype,
        sp_support_score=sp_support_score,
        sp_curve_id=sp_curve_id,
        sp_wire_asprs=sp_wire_asprs,
        sp_wire_score=sp_wire_score,
        spatial_edges=spatial_edges,
        spatial_weights=spatial_weights,
        topology_edges=topology_edges,
        topology_types=topology_types,
        topology_weights=topology_weights,
        diagnostics={
            "n_points": n_pts,
            "n_superpoints": n_sp,
            "compression_ratio": float(n_pts / max(n_sp, 1)),
            "n_spatial_edges": int(spatial_edges.shape[0]),
            "n_topology_edges": int(topology_edges.shape[0]),
            "n_topo_same_catenary": int(np.sum(topology_types == TOPO_SAME_CATENARY)),
            "n_topo_same_support": int(np.sum(topology_types == TOPO_SAME_SUPPORT)),
            "n_topo_support_conductor": int(np.sum(topology_types == TOPO_SUPPORT_CONDUCTOR)),
            "n_topo_insulator_conductor": int(np.sum(topology_types == TOPO_INSULATOR_CONDUCTOR)),
            "dense_matrix_allocated": False,
        },
    )


def save_superpoint_graph_npz(path: str | Path, graph: SuperpointGraph) -> Path:
    """Persist compact sparse superpoint graph sidecar to `superpoint_graph.npz`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        point_to_sp=graph.point_to_sp,
        sp_centroids=graph.sp_centroids,
        sp_counts=graph.sp_counts,
        sp_hag_mean=graph.sp_hag_mean,
        sp_hag_std=graph.sp_hag_std,
        sp_ground_frac=graph.sp_ground_frac,
        sp_support_object_id=graph.sp_support_object_id,
        sp_support_asset_type=graph.sp_support_asset_type,
        sp_curve_id=graph.sp_curve_id,
        sp_wire_asprs=graph.sp_wire_asprs,
        veg_evidence_score=graph.veg_evidence.veg_evidence_score,
        spatial_edges=graph.spatial_edges,
        spatial_weights=graph.spatial_weights,
        topology_edges=graph.topology_edges,
        topology_types=graph.topology_types,
        topology_weights=graph.topology_weights,
    )
    return out
