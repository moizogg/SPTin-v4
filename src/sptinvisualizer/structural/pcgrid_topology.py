"""Stage A: Sparse PCGrid 2D/3D clustering and corridor topology (SPTinVisualizer v8.5).

Inspired by PCGrid (Sensors 2025, 25(20), 6448):
- Sparse PCGrid_2D DBSCAN clustering for candidate support structures (towers/poles),
  using occupied 2D grid cells + neighbor cell density rather than dense N x N matrices.
- Sparse PCGrid_3D DBSCAN clustering for candidate conductor strands, preserving thin
  sparse wires via 26-neighbor cell density.
- Support-graph span edge discovery and scoring with:
  * physical separation and elevation compatibility,
  * longitudinal conductor occupancy along the span slab,
  * dominant wire-direction alignment (rejecting perpendicular/crossing corridors),
  * intermediate-support suppression (preventing span-skipping edges),
  * adjacent-corridor interference rejection.
- Sidecar export to `support_instances.npz` and `span_graph.npz` before label updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np


@dataclass
class SupportCandidate:
    """Initial PCGrid_2D support cluster summary (pre-Stage C refinement)."""

    support_id: int
    centroid_xy: tuple[float, float]
    z_min: float
    z_max: float
    hag_min: float
    hag_max: float
    xy_radius_m: float
    point_count: int
    mean_pylon_prob: float
    mean_pole_prob: float
    mean_vehicle_prob: float
    has_ground_contact: bool
    vertical_linearity: float


@dataclass
class SpanEdge:
    """Validated corridor span connecting two support instances."""

    span_id: int
    support_u: int
    support_v: int
    length_m: float
    azimuth_rad: float
    score: float
    conductor_point_count: int
    longitudinal_coverage: float
    orientation_alignment: float
    mean_wire_z: float


@dataclass
class PCGridTopologyResult:
    """Stage A outputs: candidate support instances, conductor clusters, and span graph."""

    support_ids_per_point: np.ndarray       # (N,) int32, 0 = none, 1..K = support_id
    conductor_cluster_per_point: np.ndarray # (N,) int32, 0 = none, 1..M = cluster_id
    supports: list[SupportCandidate]
    spans: list[SpanEdge]
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_PCGRID_CONFIG: dict[str, Any] = {
    # Support candidate selection
    "pylon_prob_threshold": 0.35,
    "pole_prob_threshold": 0.35,
    "vehicle_reject_threshold": 0.55,
    "min_support_hag_m": 0.3,
    "ground_contact_max_hag_m": 2.2,
    "min_support_height_m": 2.8,
    "min_support_points": 25,
    # PCGrid_2D clustering
    "support_cell_size_xy_m": 1.0,
    "support_min_cell_pts": 2,
    "support_eps_cells": 2,
    # PCGrid_3D conductor clustering
    "wire_prob_threshold": 0.35,
    "min_wire_hag_m": 2.5,
    "wire_cell_size_3d_m": 1.2,
    "wire_min_neighbor_pts": 3,
    "wire_min_cluster_pts": 12,
    # Span edge scoring & rejection
    "min_span_length_m": 10.0,
    "max_span_length_m": 450.0,
    "max_elevation_diff_m": 60.0,
    "corridor_half_width_m": 6.5,
    "intermediate_support_lateral_m": 5.0,
    "min_span_wire_points": 15,
    "min_longitudinal_coverage": 0.28,
    "min_orientation_alignment": 0.65,
    "min_span_score": 0.45,
    "n_longitudinal_bins": 10,
}


def _pack_2d_cells(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Pack int32 2D grid indices into unique int64 keys."""
    return (ix.astype(np.int64) << 32) | (iy.astype(np.int64) & 0xFFFFFFFF)


def _pack_3d_cells(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Pack int32 3D grid indices (offset by 2^20) into unique int64 keys."""
    bias = np.int64(1 << 20)
    ux = (ix.astype(np.int64) + bias) & 0x1FFFFF
    uy = (iy.astype(np.int64) + bias) & 0x1FFFFF
    uz = (iz.astype(np.int64) + bias) & 0x1FFFFF
    return (ux << 42) | (uy << 21) | uz


def pcgrid_2d_cluster(
    xy: np.ndarray,
    cell_size: float = 1.0,
    min_cell_pts: int = 2,
    eps_cells: int = 2,
) -> np.ndarray:
    """Sparse PCGrid_2D connected-component / DBSCAN clustering on occupied cells.

    Returns 1-based cluster IDs per input point (0 = noise). O(M) memory where
    M is the number of occupied cells — never allocates dense N x N matrices.
    """
    n = int(xy.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    origin = np.min(xy, axis=0)
    ix = np.floor((xy[:, 0] - origin[0]) / cell_size).astype(np.int32)
    iy = np.floor((xy[:, 1] - origin[1]) / cell_size).astype(np.int32)
    keys = _pack_2d_cells(ix, iy)

    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    # Recover cell coordinates for unique keys
    ux = (uniq_keys >> 32).astype(np.int32)
    uy = (uniq_keys & 0xFFFFFFFF).astype(np.int32)

    # Core cells have >= min_cell_pts
    core_mask = counts >= int(min_cell_pts)
    if not np.any(core_mask):
        return np.zeros(n, dtype=np.int32)

    key_to_idx: dict[int, int] = {int(k): i for i, k in enumerate(uniq_keys)}
    n_cells = len(uniq_keys)
    cell_labels = np.zeros(n_cells, dtype=np.int32)

    offsets = [
        (dx, dy)
        for dx in range(-eps_cells, eps_cells + 1)
        for dy in range(-eps_cells, eps_cells + 1)
        if not (dx == 0 and dy == 0)
    ]

    cur_label = 0
    for start in range(n_cells):
        if cell_labels[start] != 0 or not core_mask[start]:
            continue
        cur_label += 1
        cell_labels[start] = cur_label
        queue = [start]
        q_pos = 0
        while q_pos < len(queue):
            c = queue[q_pos]
            q_pos += 1
            cx, cy = int(ux[c]), int(uy[c])
            for dx, dy in offsets:
                nk = ((cx + dx) << 32) | ((cy + dy) & 0xFFFFFFFF)
                ni = key_to_idx.get(nk)
                if ni is not None and cell_labels[ni] == 0:
                    cell_labels[ni] = cur_label
                    if core_mask[ni]:
                        queue.append(ni)

    return cell_labels[inv].astype(np.int32)


def pcgrid_3d_cluster(
    xyz: np.ndarray,
    cell_size: float = 1.2,
    min_neighbor_pts: int = 3,
) -> np.ndarray:
    """Sparse PCGrid_3D DBSCAN clustering using 26-neighbor cell density.

    Preserves thin sparse conductor strands while rejecting isolated noise.
    Returns 1-based cluster IDs per input point (0 = noise).
    """
    n = int(xyz.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    origin = np.min(xyz, axis=0)
    ix = np.floor((xyz[:, 0] - origin[0]) / cell_size).astype(np.int32)
    iy = np.floor((xyz[:, 1] - origin[1]) / cell_size).astype(np.int32)
    iz = np.floor((xyz[:, 2] - origin[2]) / cell_size).astype(np.int32)
    keys = _pack_3d_cells(ix, iy, iz)

    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    bias = 1 << 20
    ux = ((uniq_keys >> 42) & 0x1FFFFF).astype(np.int32) - bias
    uy = ((uniq_keys >> 21) & 0x1FFFFF).astype(np.int32) - bias
    uz = (uniq_keys & 0x1FFFFF).astype(np.int32) - bias

    key_to_idx: dict[int, int] = {int(k): i for i, k in enumerate(uniq_keys)}
    n_cells = len(uniq_keys)

    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    # Compute 27-cell neighborhood point count (PCGrid_3D core criterion)
    nbr_counts = counts.copy()
    adj: list[list[int]] = [[] for _ in range(n_cells)]
    for i in range(n_cells):
        cx, cy, cz = int(ux[i]), int(uy[i]), int(uz[i])
        for dx, dy, dz in offsets:
            nk = (
                (((cx + dx + bias) & 0x1FFFFF) << 42)
                | (((cy + dy + bias) & 0x1FFFFF) << 21)
                | ((cz + dz + bias) & 0x1FFFFF)
            )
            ni = key_to_idx.get(nk)
            if ni is not None:
                adj[i].append(ni)
                nbr_counts[i] += counts[ni]

    core_mask = nbr_counts >= int(min_neighbor_pts)
    cell_labels = np.zeros(n_cells, dtype=np.int32)
    cur_label = 0
    for start in range(n_cells):
        if cell_labels[start] != 0 or not core_mask[start]:
            continue
        cur_label += 1
        cell_labels[start] = cur_label
        queue = [start]
        q_pos = 0
        while q_pos < len(queue):
            c = queue[q_pos]
            q_pos += 1
            for ni in adj[c]:
                if cell_labels[ni] == 0:
                    cell_labels[ni] = cur_label
                    if core_mask[ni]:
                        queue.append(ni)

    return cell_labels[inv].astype(np.int32)


def _principal_xy_direction(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Return unit 2D principal axis and 2D linearity ratio for XY points."""
    if xy.shape[0] < 3:
        return np.array([1.0, 0.0], dtype=np.float64), 0.0
    centered = xy - np.mean(xy, axis=0)
    cov = (centered.T @ centered) / max(len(xy), 1)
    evals, evecs = np.linalg.eigh(cov)
    l_min = max(float(evals[0]), 0.0)
    l_max = max(float(evals[1]), 0.0)
    if l_max < 1e-9:
        return np.array([1.0, 0.0], dtype=np.float64), 0.0
    axis = evecs[:, 1]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    return axis, float((l_max - l_min) / l_max)


def build_pcgrid_corridor_topology(
    xyz: np.ndarray,
    hag: np.ndarray,
    dales_probs: Optional[np.ndarray] = None,
    gridnet_probs: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> PCGridTopologyResult:
    """Run Stage A: PCGrid_2D supports, PCGrid_3D conductors, and corridor span graph.

    Args:
        xyz: (N, 3) point coordinates.
        hag: (N,) Height Above Ground (NaN allowed).
        dales_probs: Optional (N, 8) DALES probabilities (`2=cars, 3=trucks, 4=power_lines, 6=poles`).
        gridnet_probs: Optional (N, 11) GridNet-HD probabilities (`0=pylon, 1=conductor, 2=guard`).
        config: Optional dict overriding `DEFAULT_PCGRID_CONFIG`.

    Returns:
        `PCGridTopologyResult` with point-aligned support IDs, conductor clusters, and validated spans.
    """
    cfg = dict(DEFAULT_PCGRID_CONFIG)
    if config:
        cfg.update(config)

    n = int(xyz.shape[0])
    support_ids_pt = np.zeros(n, dtype=np.int32)
    conductor_ids_pt = np.zeros(n, dtype=np.int32)
    if n == 0:
        return PCGridTopologyResult(
            support_ids_per_point=support_ids_pt,
            conductor_cluster_per_point=conductor_ids_pt,
            supports=[],
            spans=[],
            diagnostics={"empty": True},
        )

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_valid = np.isfinite(hag_arr)

    pole_prob = (
        np.asarray(dales_probs[:, 6], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    vehicle_prob = (
        np.asarray(dales_probs[:, 2], dtype=np.float32)
        + np.asarray(dales_probs[:, 3], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    dales_wire_prob = (
        np.asarray(dales_probs[:, 4], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )

    pylon_prob = (
        np.asarray(gridnet_probs[:, 0], dtype=np.float32)
        if gridnet_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    gn_wire_prob = (
        np.maximum(
            np.asarray(gridnet_probs[:, 1], dtype=np.float32),
            np.asarray(gridnet_probs[:, 2], dtype=np.float32),
        )
        if gridnet_probs is not None
        else np.zeros(n, dtype=np.float32)
    )

    # 1. Candidate support points & PCGrid_2D clustering
    supp_cand_mask = (
        hag_valid
        & (hag_arr >= float(cfg["min_support_hag_m"]))
        & (
            (pylon_prob >= float(cfg["pylon_prob_threshold"]))
            | (pole_prob >= float(cfg["pole_prob_threshold"]))
        )
        & (vehicle_prob < float(cfg["vehicle_reject_threshold"]))
    )
    supp_idx = np.flatnonzero(supp_cand_mask)
    supports: list[SupportCandidate] = []

    if supp_idx.size > 0:
        raw_labels = pcgrid_2d_cluster(
            xyz[supp_idx, :2],
            cell_size=float(cfg["support_cell_size_xy_m"]),
            min_cell_pts=int(cfg["support_min_cell_pts"]),
            eps_cells=int(cfg["support_eps_cells"]),
        )
        next_sid = 1
        for cid in range(1, int(raw_labels.max()) + 1):
            local_m = raw_labels == cid
            pts_idx = supp_idx[local_m]
            if pts_idx.size < int(cfg["min_support_points"]):
                continue
            pts = xyz[pts_idx]
            h_pts = hag_arr[pts_idx]
            z_min, z_max = float(np.min(pts[:, 2])), float(np.max(pts[:, 2]))
            h_min, h_max = float(np.min(h_pts)), float(np.max(h_pts))
            if (z_max - z_min) < float(cfg["min_support_height_m"]):
                continue

            cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
            xy_rad = float(np.percentile(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy), 95))

            # Vertical PCA linearity check
            centered = pts - np.mean(pts, axis=0)
            cov = (centered.T @ centered) / max(len(pts), 1)
            evals, evecs = np.linalg.eigh(cov)
            v_lin = float((evals[2] - evals[1]) / max(evals[2], 1e-9))
            v_axis_z = abs(float(evecs[2, 2]))
            vert_score = float(v_lin * v_axis_z)

            mean_veh = float(np.mean(vehicle_prob[pts_idx]))
            if mean_veh >= float(cfg["vehicle_reject_threshold"]):
                continue

            supports.append(
                SupportCandidate(
                    support_id=next_sid,
                    centroid_xy=(cx, cy),
                    z_min=z_min,
                    z_max=z_max,
                    hag_min=h_min,
                    hag_max=h_max,
                    xy_radius_m=xy_rad,
                    point_count=int(pts_idx.size),
                    mean_pylon_prob=float(np.mean(pylon_prob[pts_idx])),
                    mean_pole_prob=float(np.mean(pole_prob[pts_idx])),
                    mean_vehicle_prob=mean_veh,
                    has_ground_contact=bool(h_min <= float(cfg["ground_contact_max_hag_m"])),
                    vertical_linearity=vert_score,
                )
            )
            support_ids_pt[pts_idx] = next_sid
            next_sid += 1

    # 2. Candidate conductor points & PCGrid_3D clustering
    wire_prob = np.maximum(dales_wire_prob, gn_wire_prob)
    wire_cand_mask = (
        hag_valid
        & (hag_arr >= float(cfg["min_wire_hag_m"]))
        & (wire_prob >= float(cfg["wire_prob_threshold"]))
        & (support_ids_pt == 0)
    )
    wire_idx = np.flatnonzero(wire_cand_mask)
    n_wire_clusters = 0
    if wire_idx.size > 0:
        w_labels = pcgrid_3d_cluster(
            xyz[wire_idx],
            cell_size=float(cfg["wire_cell_size_3d_m"]),
            min_neighbor_pts=int(cfg["wire_min_neighbor_pts"]),
        )
        next_wid = 1
        for cid in range(1, int(w_labels.max()) + 1):
            local_m = w_labels == cid
            if int(np.sum(local_m)) < int(cfg["wire_min_cluster_pts"]):
                continue
            conductor_ids_pt[wire_idx[local_m]] = next_wid
            next_wid += 1
        n_wire_clusters = next_wid - 1

    # 3. Support-graph span edge discovery & adjacent-corridor rejection
    spans: list[SpanEdge] = []
    valid_wire_idx = np.flatnonzero(conductor_ids_pt > 0)
    wire_xyz = xyz[valid_wire_idx] if valid_wire_idx.size > 0 else np.zeros((0, 3), dtype=np.float64)

    n_sup = len(supports)
    sup_xy = (
        np.array([s.centroid_xy for s in supports], dtype=np.float64)
        if n_sup > 0
        else np.zeros((0, 2), dtype=np.float64)
    )

    rejected_intermediate = 0
    rejected_orientation = 0
    rejected_coverage = 0
    next_span_id = 1

    for i in range(n_sup):
        su = supports[i]
        for j in range(i + 1, n_sup):
            sv = supports[j]
            dx = sv.centroid_xy[0] - su.centroid_xy[0]
            dy = sv.centroid_xy[1] - su.centroid_xy[1]
            dist = float(np.hypot(dx, dy))
            if dist < float(cfg["min_span_length_m"]) or dist > float(cfg["max_span_length_m"]):
                continue
            if abs(su.z_max - sv.z_max) > float(cfg["max_elevation_diff_m"]):
                continue

            ux, uy = dx / dist, dy / dist

            # Intermediate-support check: reject edge if another support lies strictly between u and v
            has_intermediate = False
            for k in range(n_sup):
                if k == i or k == j:
                    continue
                rx = sup_xy[k, 0] - su.centroid_xy[0]
                ry = sup_xy[k, 1] - su.centroid_xy[1]
                proj = rx * ux + ry * uy
                if 0.12 * dist < proj < 0.88 * dist:
                    lat = abs(-rx * uy + ry * ux)
                    if lat <= float(cfg["intermediate_support_lateral_m"]):
                        has_intermediate = True
                        break
            if has_intermediate:
                rejected_intermediate += 1
                continue

            if wire_xyz.shape[0] == 0:
                continue

            # Extract candidate conductor points inside corridor slab [0.05*L, 0.95*L] x [-half_w, half_w]
            wx = wire_xyz[:, 0] - su.centroid_xy[0]
            wy = wire_xyz[:, 1] - su.centroid_xy[1]
            s_coord = wx * ux + wy * uy
            t_coord = -wx * uy + wy * ux
            z_lo = min(su.z_min, sv.z_min) + 1.5
            z_hi = max(su.z_max, sv.z_max) + 5.0
            in_slab = (
                (s_coord >= 0.05 * dist)
                & (s_coord <= 0.95 * dist)
                & (np.abs(t_coord) <= float(cfg["corridor_half_width_m"]))
                & (wire_xyz[:, 2] >= z_lo)
                & (wire_xyz[:, 2] <= z_hi)
            )
            slab_pts = wire_xyz[in_slab]
            slab_s = s_coord[in_slab]
            if slab_pts.shape[0] < int(cfg["min_span_wire_points"]):
                rejected_coverage += 1
                continue

            # Longitudinal bin coverage along the span
            n_bins = int(cfg["n_longitudinal_bins"])
            bin_idx = np.clip(
                np.floor((slab_s - 0.05 * dist) / max(0.90 * dist, 1e-6) * n_bins).astype(np.int32),
                0,
                n_bins - 1,
            )
            coverage = float(len(np.unique(bin_idx)) / n_bins)
            if coverage < float(cfg["min_longitudinal_coverage"]):
                rejected_coverage += 1
                continue

            # Orientation alignment check (rejects perpendicular crossing corridors!)
            w_axis, w_lin = _principal_xy_direction(slab_pts[:, :2])
            alignment = abs(float(w_axis[0] * ux + w_axis[1] * uy))
            if alignment < float(cfg["min_orientation_alignment"]):
                rejected_orientation += 1
                continue

            # Composite span score
            elev_compat = float(np.clip(1.0 - abs(su.z_max - sv.z_max) / float(cfg["max_elevation_diff_m"]), 0.0, 1.0))
            pts_factor = float(np.clip(slab_pts.shape[0] / 80.0, 0.0, 1.0))
            score = float(
                0.40 * coverage
                + 0.30 * alignment
                + 0.15 * pts_factor
                + 0.15 * elev_compat
            )
            if score < float(cfg["min_span_score"]):
                continue

            spans.append(
                SpanEdge(
                    span_id=next_span_id,
                    support_u=su.support_id,
                    support_v=sv.support_id,
                    length_m=dist,
                    azimuth_rad=float(np.arctan2(dy, dx)),
                    score=score,
                    conductor_point_count=int(slab_pts.shape[0]),
                    longitudinal_coverage=coverage,
                    orientation_alignment=alignment,
                    mean_wire_z=float(np.mean(slab_pts[:, 2])),
                )
            )
            next_span_id += 1

    return PCGridTopologyResult(
        support_ids_per_point=support_ids_pt,
        conductor_cluster_per_point=conductor_ids_pt,
        supports=supports,
        spans=spans,
        diagnostics={
            "n_support_candidates": len(supports),
            "n_wire_clusters": n_wire_clusters,
            "n_spans": len(spans),
            "rejected_intermediate_edges": rejected_intermediate,
            "rejected_orientation_edges": rejected_orientation,
            "rejected_coverage_edges": rejected_coverage,
        },
    )


def save_support_instances_npz(
    path: str | Path,
    support_ids_per_point: np.ndarray,
    supports: list[SupportCandidate],
    extra_arrays: Optional[Mapping[str, np.ndarray]] = None,
) -> Path:
    """Persist support instances and metadata to `support_instances.npz`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "support_ids_per_point": np.asarray(support_ids_per_point, dtype=np.int32),
        "support_id": np.array([s.support_id for s in supports], dtype=np.int32),
        "centroid_xy": np.array([s.centroid_xy for s in supports], dtype=np.float64).reshape(-1, 2),
        "z_min": np.array([s.z_min for s in supports], dtype=np.float32),
        "z_max": np.array([s.z_max for s in supports], dtype=np.float32),
        "hag_min": np.array([s.hag_min for s in supports], dtype=np.float32),
        "hag_max": np.array([s.hag_max for s in supports], dtype=np.float32),
        "xy_radius_m": np.array([s.xy_radius_m for s in supports], dtype=np.float32),
        "point_count": np.array([s.point_count for s in supports], dtype=np.int32),
        "has_ground_contact": np.array([s.has_ground_contact for s in supports], dtype=np.uint8),
    }
    if extra_arrays:
        payload.update(extra_arrays)
    np.savez_compressed(out, **payload)
    return out


def save_span_graph_npz(path: str | Path, spans: list[SpanEdge]) -> Path:
    """Persist validated corridor span edges to `span_graph.npz`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        span_id=np.array([e.span_id for e in spans], dtype=np.int32),
        support_u=np.array([e.support_u for e in spans], dtype=np.int32),
        support_v=np.array([e.support_v for e in spans], dtype=np.int32),
        length_m=np.array([e.length_m for e in spans], dtype=np.float32),
        azimuth_rad=np.array([e.azimuth_rad for e in spans], dtype=np.float32),
        score=np.array([e.score for e in spans], dtype=np.float32),
        conductor_point_count=np.array([e.conductor_point_count for e in spans], dtype=np.int32),
        longitudinal_coverage=np.array([e.longitudinal_coverage for e in spans], dtype=np.float32),
        orientation_alignment=np.array([e.orientation_alignment for e in spans], dtype=np.float32),
        mean_wire_z=np.array([e.mean_wire_z for e in spans], dtype=np.float32),
    )
    return out
