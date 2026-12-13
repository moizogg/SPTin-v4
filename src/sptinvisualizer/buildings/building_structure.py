"""Module C: Multi-Orientation 3D Building Structure Engine.

Models buildings as spatially connected 3D structural surfaces rather than
flat horizontal roof footprints:
- Multi-scale density-adapted 3D PCA geometry (normals, planarity, linearity,
  scattering, roughness, normal consistency).
- Orientation-independent roof-plane detection (flat, gabled, hipped, sloped
  roofs up to 68 degrees; zero `|n_z| > 0.9` restriction).
- Roof-facet assembly across shared ridges/eaves into unified BuildingHypotheses.
- Dedicated vertical facade detection (`|n_z| < 0.45`) with tree-trunk/pole rejection.
- Separate structural route for freestanding compound/boundary walls.
- Rooftop clutter structural association (water tanks, AC units, parapets)
  without filling courtyards or overhanging trees.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

# Internal component codes (mapped to ASPRS 6 when accepted as building)
COMP_NONE = np.uint8(0)
COMP_ROOF = np.uint8(1)
COMP_FACADE = np.uint8(2)
COMP_BOUNDARY_WALL = np.uint8(3)
COMP_ROOFTOP_CLUTTER = np.uint8(4)


@dataclass
class BuildingStructureConfig:
    """Configurable thresholds for 3D building structural extraction."""

    # Multi-scale PCA
    fine_k: int = 12
    coarse_k: int = 24
    # Orientation-independent roof plane detection
    min_roof_hag_m: float = 1.6
    max_roof_hag_m: float = 120.0
    max_roof_slope_deg: float = 68.0       # Supports steep pitched/gabled/hipped roofs!
    min_roof_planarity: float = 0.54
    max_roof_scattering: float = 0.28
    roof_grow_radius_m: float = 1.25
    roof_normal_tol_deg: float = 12.0
    roof_plane_dist_tol_m: float = 0.14
    min_roof_points: int = 12
    min_roof_area_m2: float = 4.0
    max_roof_rms_m: float = 0.10
    # Roof assembly
    roof_assembly_gap_m: float = 1.2
    # Vertical facade detection (|n_z| < 0.45)
    max_facade_nz: float = 0.45
    min_facade_hag_m: float = 0.15
    min_facade_planarity: float = 0.45
    max_facade_linearity: float = 0.72     # Rejects narrow poles & tree trunks
    max_facade_scattering: float = 0.25
    facade_grow_radius_m: float = 1.15
    facade_normal_tol_deg: float = 22.0
    facade_plane_dist_tol_m: float = 0.25
    min_facade_points: int = 10
    min_facade_span_h_m: float = 1.2
    min_facade_span_z_m: float = 0.9
    facade_roof_attach_m: float = 1.6
    # Freestanding compound / boundary wall route
    min_wall_span_h_m: float = 2.5
    min_wall_span_z_m: float = 1.0
    max_wall_span_z_m: float = 5.5
    max_wall_thickness_m: float = 0.85
    max_wall_ground_gap_m: float = 0.75
    min_wall_planarity: float = 0.52
    # Rooftop clutter structural association
    clutter_xy_tol_m: float = 0.75
    clutter_min_dz_m: float = 0.05
    clutter_max_dz_m: float = 3.2
    clutter_max_scattering: float = 0.34
    clutter_max_footprint_m2: float = 25.0


@dataclass
class MultiScaleGeometry:
    """Multi-scale 3D local geometric descriptors."""

    normals: np.ndarray           # (N, 3) float32 upward-oriented unit normals
    planarity: np.ndarray         # (N,) float32 [0, 1]
    linearity: np.ndarray         # (N,) float32 [0, 1]
    scattering: np.ndarray        # (N,) float32 [0, 1]
    roughness: np.ndarray         # (N,) float32 (meters)
    normal_consistency: np.ndarray  # (N,) float32 [0, 1]
    z_variation: np.ndarray       # (N,) float32 (meters)
    fine_radius_m: float
    coarse_radius_m: float


@dataclass
class PlanarPrimitive:
    """Detected 3D planar surface (roof facet, facade, or boundary wall)."""

    plane_id: int
    role: str                     # "roof" | "facade" | "boundary_wall"
    normal: np.ndarray            # (3,) unit normal
    centroid: np.ndarray          # (3,) centroid
    d: float                      # plane offset: normal . x + d = 0
    area_m2: float
    span_h_m: float
    span_z_m: float
    residual_rms_m: float
    slope_deg: float
    z_min: float
    z_max: float
    point_indices: np.ndarray
    semantic_support: float = 0.0


@dataclass
class BuildingHypothesis:
    """Structured 3D building or freestanding compound wall object."""

    object_id: int
    object_type: str              # flat_roof_building | pitched_roof_building | complex_roof_building | freestanding_compound_wall | uncertain_building_structure
    roof_plane_ids: list[int] = field(default_factory=list)
    facade_ids: list[int] = field(default_factory=list)
    boundary_wall_ids: list[int] = field(default_factory=list)
    clutter_point_count: int = 0
    structural_confidence: float = 0.0
    supporting_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class BuildingStructureResult:
    """Outputs of the 3D Building Structure Engine."""

    geometry: MultiScaleGeometry
    planes: list[PlanarPrimitive]
    facades: list[PlanarPrimitive]
    boundary_walls: list[PlanarPrimitive]
    building_instances: list[BuildingHypothesis]
    building_mask: np.ndarray             # (N,) bool
    component_type: np.ndarray            # (N,) uint8 (COMP_*)
    building_id: np.ndarray               # (N,) int32 (0 = none, >=1 = object_id)
    structural_confidence: np.ndarray     # (N,) float32 [0, 1]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _pca_for_subset(xyz: np.ndarray, tree: cKDTree, subset_idx: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized 3D PCA descriptors for `subset_idx`."""
    m = subset_idx.size
    if m == 0:
        z3 = np.zeros((0, 3), dtype=np.float32)
        z1 = np.zeros(0, dtype=np.float32)
        return z3, z1, z1, z1, z1, z1

    k_eff = min(max(4, k), xyz.shape[0])
    _, nn_idx = tree.query(xyz[subset_idx], k=k_eff)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]

    # Process in bounded chunks to keep peak RAM small on large clouds
    normals = np.zeros((m, 3), dtype=np.float32)
    planarity = np.zeros(m, dtype=np.float32)
    linearity = np.zeros(m, dtype=np.float32)
    scattering = np.zeros(m, dtype=np.float32)
    roughness = np.zeros(m, dtype=np.float32)
    z_var = np.zeros(m, dtype=np.float32)

    chunk_sz = 50_000
    for s in range(0, m, chunk_sz):
        e = min(m, s + chunk_sz)
        nbrs = xyz[nn_idx[s:e]]  # (C, k, 3)
        mean = np.mean(nbrs, axis=1, keepdims=True)
        diff = nbrs - mean
        cov = np.einsum("cki,ckj->cij", diff, diff) / max(1, k_eff - 1)
        evals, evecs = np.linalg.eigh(cov)  # ascending: e0 <= e1 <= e2
        evals = np.maximum(evals, 0.0)
        l3, l2, l1 = evals[:, 0], evals[:, 1], evals[:, 2]
        denom = np.maximum(l1, 1e-12)

        lin = (l1 - l2) / denom
        pla = (l2 - l3) / denom
        sca = l3 / denom

        nrm = evecs[:, :, 0].copy()
        flip = nrm[:, 2] < 0.0
        nrm[flip] = -nrm[flip]
        nlen = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        nrm /= nlen

        normals[s:e] = nrm.astype(np.float32)
        linearity[s:e] = np.clip(lin, 0.0, 1.0).astype(np.float32)
        planarity[s:e] = np.clip(pla, 0.0, 1.0).astype(np.float32)
        scattering[s:e] = np.clip(sca, 0.0, 1.0).astype(np.float32)
        roughness[s:e] = np.sqrt(l3).astype(np.float32)
        z_var[s:e] = np.std(nbrs[:, :, 2], axis=1).astype(np.float32)

    return normals, planarity, linearity, scattering, roughness, z_var


def compute_multiscale_geometry(
    xyz: np.ndarray,
    active_mask: np.ndarray | None = None,
    config: BuildingStructureConfig | None = None,
) -> MultiScaleGeometry:
    """Compute multi-scale 3D PCA geometry adapted to point spacing."""
    cfg = config or BuildingStructureConfig()
    pts = np.asarray(xyz, dtype=np.float64)
    n = pts.shape[0]
    subset = np.flatnonzero(active_mask) if active_mask is not None else np.arange(n, dtype=np.int64)

    normals = np.zeros((n, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    planarity = np.zeros(n, dtype=np.float32)
    linearity = np.zeros(n, dtype=np.float32)
    scattering = np.zeros(n, dtype=np.float32)
    roughness = np.zeros(n, dtype=np.float32)
    normal_consistency = np.zeros(n, dtype=np.float32)
    z_var = np.zeros(n, dtype=np.float32)

    if subset.size < 4:
        return MultiScaleGeometry(
            normals=normals,
            planarity=planarity,
            linearity=linearity,
            scattering=scattering,
            roughness=roughness,
            normal_consistency=normal_consistency,
            z_variation=z_var,
            fine_radius_m=0.0,
            coarse_radius_m=0.0,
        )

    tree = cKDTree(pts)
    n_f, p_f, l_f, s_f, r_f, zv_f = _pca_for_subset(pts, tree, subset, k=cfg.fine_k)
    n_c, p_c, l_c, s_c, r_c, zv_c = _pca_for_subset(pts, tree, subset, k=cfg.coarse_k)

    # Combine fine & coarse scales: keep sharper normal from fine scale, max planarity
    # across scales (so thin roofs/walls near edges aren't blurred), and normal consistency
    # as |dot(n_fine, n_coarse)|.
    cons = np.abs(np.sum(n_f * n_c, axis=1))
    normals[subset] = n_f
    planarity[subset] = np.maximum(p_f, p_c)
    linearity[subset] = 0.5 * (l_f + l_c)
    scattering[subset] = np.minimum(s_f, s_c)
    roughness[subset] = 0.5 * (r_f + r_c)
    normal_consistency[subset] = np.clip(cons, 0.0, 1.0)
    z_var[subset] = np.maximum(zv_f, zv_c)

    # Record effective fine/coarse radii
    sample_sub = subset[:: max(1, subset.size // 500)]
    d_f, _ = tree.query(pts[sample_sub], k=min(cfg.fine_k, n))
    d_c, _ = tree.query(pts[sample_sub], k=min(cfg.coarse_k, n))
    fine_r = float(np.median(d_f[:, -1])) if d_f.ndim == 2 else 0.0
    coarse_r = float(np.median(d_c[:, -1])) if d_c.ndim == 2 else 0.0

    return MultiScaleGeometry(
        normals=normals,
        planarity=planarity,
        linearity=linearity,
        scattering=scattering,
        roughness=roughness,
        normal_consistency=normal_consistency,
        z_variation=z_var,
        fine_radius_m=round(fine_r, 3),
        coarse_radius_m=round(coarse_r, 3),
    )


def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """Fit plane via SVD; return (centroid, unit_normal, d, rms, area_m2, span_h_m, span_z_m)."""
    centroid = np.mean(pts, axis=0)
    diff = pts - centroid[None, :]
    _, _, vt = np.linalg.svd(diff, full_matrices=False)
    normal = vt[-1].copy()
    if normal[2] < 0.0:
        normal = -normal
    norm_len = float(np.linalg.norm(normal))
    normal = normal / norm_len if norm_len > 1e-12 else np.array([0.0, 0.0, 1.0])
    d = -float(np.dot(normal, centroid))
    signed_dist = diff @ normal
    rms = float(np.sqrt(np.mean(signed_dist * signed_dist)))

    # True in-plane 2D oriented bounding box area (works for horizontal, pitched, AND vertical planes!)
    u_axis, v_axis = vt[0], vt[1]
    pu = diff @ u_axis
    pv = diff @ v_axis
    area_m2 = float(np.ptp(pu) * np.ptp(pv))

    # Horizontal span (along XY projection) and vertical span
    xy_diff = diff[:, :2]
    _, _, vt_xy = np.linalg.svd(xy_diff, full_matrices=False)
    span_h = float(np.ptp(xy_diff @ vt_xy[0]))
    span_z = float(np.ptp(pts[:, 2]))
    return centroid, normal, d, rms, area_m2, span_h, span_z


def _region_grow_planes(
    pts: np.ndarray,
    normals: np.ndarray,
    planarity: np.ndarray,
    cand_indices: np.ndarray,
    grow_radius_m: float,
    normal_tol_deg: float,
    plane_dist_tol_m: float,
    min_points: int,
    role: str,
    start_plane_id: int,
    semantic_prior: np.ndarray | None = None,
) -> list[PlanarPrimitive]:
    """Orientation-independent normal + plane-distance region growing."""
    if cand_indices.size < min_points:
        return []

    sub_pts = pts[cand_indices]
    sub_nrm = normals[cand_indices]
    sub_pla = planarity[cand_indices]
    tree = cKDTree(sub_pts)
    cos_tol = float(np.cos(np.deg2rad(normal_tol_deg)))

    # Seed from highest planarity first
    seed_order = np.argsort(-sub_pla)
    visited = np.zeros(cand_indices.size, dtype=bool)
    primitives: list[PlanarPrimitive] = []
    pid = start_plane_id

    for seed in seed_order:
        if visited[seed]:
            continue
        visited[seed] = True
        seed_n = sub_nrm[seed]
        seed_p = sub_pts[seed]
        region = [int(seed)]
        q = deque([int(seed)])

        while q:
            cur = q.popleft()
            nbrs = tree.query_ball_point(sub_pts[cur], r=grow_radius_m)
            for nb in nbrs:
                if visited[nb]:
                    continue
                if abs(float(np.dot(sub_nrm[nb], seed_n))) < cos_tol:
                    continue
                if abs(float(np.dot(sub_pts[nb] - seed_p, seed_n))) > plane_dist_tol_m * 1.5:
                    continue
                visited[nb] = True
                region.append(nb)
                q.append(nb)

        if len(region) < min_points:
            continue

        reg_local = np.array(region, dtype=np.int64)
        reg_pts = sub_pts[reg_local]
        centroid, normal, d, rms, area_m2, span_h, span_z = _fit_plane_svd(reg_pts)

        # Refine inliers strictly within plane_dist_tol_m
        dist_to_plane = np.abs(reg_pts @ normal + d)
        inliers = dist_to_plane <= plane_dist_tol_m
        if int(np.sum(inliers)) < min_points:
            continue

        inlier_local = reg_local[inliers]
        inlier_global = cand_indices[inlier_local]
        centroid, normal, d, rms, area_m2, span_h, span_z = _fit_plane_svd(pts[inlier_global])
        slope_deg = float(np.rad2deg(np.arccos(np.clip(abs(float(normal[2])), 0.0, 1.0))))
        sem_sup = float(np.mean(semantic_prior[inlier_global])) if semantic_prior is not None else 0.0

        primitives.append(
            PlanarPrimitive(
                plane_id=pid,
                role=role,
                normal=normal,
                centroid=centroid,
                d=d,
                area_m2=round(area_m2, 3),
                span_h_m=round(span_h, 3),
                span_z_m=round(span_z, 3),
                residual_rms_m=round(rms, 4),
                slope_deg=round(slope_deg, 2),
                z_min=round(float(np.min(pts[inlier_global, 2])), 3),
                z_max=round(float(np.max(pts[inlier_global, 2])), 3),
                point_indices=inlier_global,
                semantic_support=round(sem_sup, 4),
            )
        )
        pid += 1

    return primitives


def _assemble_roof_planes(
    pts: np.ndarray,
    roof_planes: list[PlanarPrimitive],
    gap_m: float,
) -> list[list[int]]:
    """Connect roof facets sharing ridges/eaves (3D proximity) into building roof groups."""
    m = len(roof_planes)
    if m == 0:
        return []
    trees = [cKDTree(pts[p.point_indices]) for p in roof_planes]
    adj: list[list[int]] = [[] for _ in range(m)]

    for i in range(m):
        pi = roof_planes[i]
        for j in range(i + 1, m):
            pj = roof_planes[j]
            # Fast bounding-box Z check: facets on same roof must have overlapping or close Z
            if pi.z_max + gap_m < pj.z_min or pj.z_max + gap_m < pi.z_min:
                continue
            # Query 3D nearest distance between the two facet point sets
            dists, _ = trees[j].query(pts[pi.point_indices], k=1, distance_upper_bound=gap_m)
            if np.any(np.isfinite(dists)):
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * m
    groups: list[list[int]] = []
    for i in range(m):
        if visited[i]:
            continue
        comp = []
        q = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        groups.append(comp)
    return groups


def run_building_structure_engine(
    xyz: np.ndarray,
    hag: np.ndarray,
    ground_mask: np.ndarray,
    hag_reliability: np.ndarray | None = None,
    building_semantic_prior: np.ndarray | None = None,
    veg_semantic_prior: np.ndarray | None = None,
    config: BuildingStructureConfig | None = None,
) -> BuildingStructureResult:
    """Run orientation-independent roof, facade, boundary wall, and clutter extraction."""
    cfg = config or BuildingStructureConfig()
    pts = np.asarray(xyz, dtype=np.float64)
    n = pts.shape[0]
    hag_arr = np.asarray(hag, dtype=np.float32)
    gnd_mask = np.asarray(ground_mask, dtype=bool)
    non_ground = (~gnd_mask) & np.isfinite(hag_arr)

    # 1. Multi-scale 3D geometry on non-ground points
    geom = compute_multiscale_geometry(pts, active_mask=non_ground, config=cfg)

    # 2. Orientation-independent roof plane detection (flat + pitched up to 68 deg!)
    min_roof_nz = float(np.cos(np.deg2rad(cfg.max_roof_slope_deg)))
    roof_cand_mask = (
        non_ground
        & (hag_arr >= cfg.min_roof_hag_m)
        & (hag_arr <= cfg.max_roof_hag_m)
        & (np.abs(geom.normals[:, 2]) >= min_roof_nz)
        & (geom.planarity >= cfg.min_roof_planarity)
        & (geom.scattering <= cfg.max_roof_scattering)
    )
    if veg_semantic_prior is not None:
        roof_cand_mask &= (np.asarray(veg_semantic_prior, dtype=np.float32) < 0.55)

    raw_roofs = _region_grow_planes(
        pts,
        geom.normals,
        geom.planarity,
        np.flatnonzero(roof_cand_mask),
        grow_radius_m=cfg.roof_grow_radius_m,
        normal_tol_deg=cfg.roof_normal_tol_deg,
        plane_dist_tol_m=cfg.roof_plane_dist_tol_m,
        min_points=cfg.min_roof_points,
        role="roof",
        start_plane_id=1,
        semantic_prior=building_semantic_prior,
    )
    roof_planes = [
        p for p in raw_roofs
        if p.area_m2 >= cfg.min_roof_area_m2 and p.residual_rms_m <= cfg.max_roof_rms_m
    ]
    # Post-fit ridge/eave/edge absorption: recover non-ground points lying right on a
    # verified roof plane whose local PCA normal was blurred at a ridge or roof-wall edge.
    if roof_planes:
        assigned_roof = np.zeros(n, dtype=bool)
        for rp in roof_planes:
            assigned_roof[rp.point_indices] = True
        unassigned_ng = np.flatnonzero(non_ground & (~assigned_roof) & (hag_arr >= cfg.min_roof_hag_m))
        if unassigned_ng.size > 0:
            for rp in roof_planes:
                r_pts = pts[rp.point_indices]
                r_tree_3d = cKDTree(r_pts)
                dist_plane = np.abs(pts[unassigned_ng] @ rp.normal + rp.d)
                on_plane = dist_plane <= cfg.roof_plane_dist_tol_m
                if not np.any(on_plane):
                    continue
                cand_e = unassigned_ng[on_plane]
                d3, _ = r_tree_3d.query(pts[cand_e], k=1, distance_upper_bound=cfg.roof_grow_radius_m)
                add_idx = cand_e[np.isfinite(d3) & (~assigned_roof[cand_e])]
                if add_idx.size > 0:
                    rp.point_indices = np.concatenate([rp.point_indices, add_idx])
                    assigned_roof[add_idx] = True

    # 3. Assemble roof facets (ridges & eaves) into unified BuildingHypotheses
    roof_groups = _assemble_roof_planes(pts, roof_planes, gap_m=cfg.roof_assembly_gap_m)
    building_instances: list[BuildingHypothesis] = []
    roof_idx_to_obj: dict[int, int] = {}

    for grp in roof_groups:
        obj_id = len(building_instances) + 1
        facets = [roof_planes[i] for i in grp]
        slopes = [f.slope_deg for f in facets]
        n_pitched = sum(1 for s in slopes if s >= 12.0)
        if len(facets) == 1 and slopes[0] < 12.0:
            obj_type = "flat_roof_building"
        elif n_pitched >= 1 and len(facets) <= 4:
            obj_type = "pitched_roof_building"
        else:
            obj_type = "complex_roof_building"

        total_area = sum(f.area_m2 for f in facets)
        mean_rms = float(np.mean([f.residual_rms_m for f in facets]))
        conf = float(np.clip(0.65 + 0.25 * min(1.0, total_area / 30.0) - mean_rms, 0.4, 0.98))

        hyp = BuildingHypothesis(
            object_id=obj_id,
            object_type=obj_type,
            roof_plane_ids=[f.plane_id for f in facets],
            structural_confidence=round(conf, 4),
            supporting_evidence={
                "roof_facet_count": len(facets),
                "total_roof_area_m2": round(total_area, 2),
                "max_roof_slope_deg": round(max(slopes), 2),
                "mean_residual_rms_m": round(mean_rms, 4),
            },
        )
        building_instances.append(hyp)
        for i in grp:
            roof_idx_to_obj[i] = obj_id

    # Mark roof points first
    building_mask = np.zeros(n, dtype=bool)
    component_type = np.full(n, COMP_NONE, dtype=np.uint8)
    building_id = np.zeros(n, dtype=np.int32)
    structural_conf = np.zeros(n, dtype=np.float32)

    all_roof_pts_list = []
    all_roof_obj_list = []
    for i, rp in enumerate(roof_planes):
        oid = roof_idx_to_obj[i]
        idx = rp.point_indices
        building_mask[idx] = True
        component_type[idx] = COMP_ROOF
        building_id[idx] = oid
        structural_conf[idx] = building_instances[oid - 1].structural_confidence
        all_roof_pts_list.append(pts[idx])
        all_roof_obj_list.append(np.full(idx.size, oid, dtype=np.int32))

    roof_tree = cKDTree(np.vstack(all_roof_pts_list)) if all_roof_pts_list else None
    roof_obj_lookup = np.concatenate(all_roof_obj_list) if all_roof_obj_list else np.empty(0, dtype=np.int32)

    # 4. Dedicated Vertical Facade & Freestanding Boundary Wall Detection (|n_z| < 0.45)
    vert_cand_mask = (
        non_ground
        & (~building_mask)
        & (hag_arr >= cfg.min_facade_hag_m)
        & (np.abs(geom.normals[:, 2]) < cfg.max_facade_nz)
        & (geom.planarity >= cfg.min_facade_planarity)
        & (geom.linearity <= cfg.max_facade_linearity)
        & (geom.scattering <= cfg.max_facade_scattering)
    )
    next_pid = (max((p.plane_id for p in roof_planes), default=0) + 1)
    raw_verticals = _region_grow_planes(
        pts,
        geom.normals,
        geom.planarity,
        np.flatnonzero(vert_cand_mask),
        grow_radius_m=cfg.facade_grow_radius_m,
        normal_tol_deg=cfg.facade_normal_tol_deg,
        plane_dist_tol_m=cfg.facade_plane_dist_tol_m,
        min_points=cfg.min_facade_points,
        role="facade",
        start_plane_id=next_pid,
        semantic_prior=building_semantic_prior,
    )

    facades: list[PlanarPrimitive] = []
    boundary_walls: list[PlanarPrimitive] = []
    rejected_verticals = 0

    for vp in raw_verticals:
        # Reject narrow vertical cylinders (tree trunks, poles) or tiny vertical scraps
        if vp.span_h_m < cfg.min_facade_span_h_m or vp.span_z_m < cfg.min_facade_span_z_m:
            rejected_verticals += 1
            continue

        idx = vp.point_indices
        mean_lin = float(np.mean(geom.linearity[idx]))
        mean_pla = float(np.mean(geom.planarity[idx]))
        # Extra trunk/pole guard: tree trunks are narrow & linear with small aspect width
        if mean_lin > 0.65 and vp.span_h_m < 1.8:
            rejected_verticals += 1
            continue

        # Check 3D attachment to any detected roof assembly -> Building Facade!
        attached_oid = 0
        if roof_tree is not None:
            dists, nn = roof_tree.query(pts[idx], k=1, distance_upper_bound=cfg.facade_roof_attach_m)
            hits = np.isfinite(dists)
            if np.any(hits):
                hit_oids = roof_obj_lookup[nn[hits]]
                vals, cnts = np.unique(hit_oids, return_counts=True)
                attached_oid = int(vals[int(np.argmax(cnts))])

        if attached_oid > 0:
            vp.role = "facade"
            facades.append(vp)
            building_instances[attached_oid - 1].facade_ids.append(vp.plane_id)
            building_mask[idx] = True
            component_type[idx] = COMP_FACADE
            building_id[idx] = attached_oid
            structural_conf[idx] = max(0.60, building_instances[attached_oid - 1].structural_confidence * 0.90)
            continue

        # Otherwise check separate Freestanding Compound / Boundary Wall route!
        min_hag_wall = float(np.percentile(hag_arr[idx], 10))
        thickness_p90 = float(np.percentile(np.abs(pts[idx] @ vp.normal + vp.d), 90)) * 2.0
        is_compound_wall = (
            vp.span_h_m >= cfg.min_wall_span_h_m
            and cfg.min_wall_span_z_m <= vp.span_z_m <= cfg.max_wall_span_z_m
            and thickness_p90 <= cfg.max_wall_thickness_m
            and min_hag_wall <= cfg.max_wall_ground_gap_m
            and mean_pla >= cfg.min_wall_planarity
        )
        if is_compound_wall:
            vp.role = "boundary_wall"
            boundary_walls.append(vp)
            obj_id = len(building_instances) + 1
            conf_w = float(np.clip(0.55 + 0.25 * mean_pla, 0.50, 0.85))
            building_instances.append(
                BuildingHypothesis(
                    object_id=obj_id,
                    object_type="freestanding_compound_wall",
                    boundary_wall_ids=[vp.plane_id],
                    structural_confidence=round(conf_w, 4),
                    supporting_evidence={
                        "span_h_m": vp.span_h_m,
                        "span_z_m": vp.span_z_m,
                        "thickness_p90_m": round(thickness_p90, 3),
                        "min_hag_m": round(min_hag_wall, 3),
                    },
                )
            )
            building_mask[idx] = True
            component_type[idx] = COMP_BOUNDARY_WALL
            building_id[idx] = obj_id
            structural_conf[idx] = conf_w
        else:
            rejected_verticals += 1

    # 5. Rooftop Clutter Structural Association (water tanks, AC units, parapets)
    # Strictly requires XY containment on a roof plane and bounded height above roof
    # (never fills courtyards at ground level or tall overhanging trees!).
    clutter_total = 0
    if roof_planes:
        rem_idx = np.flatnonzero(non_ground & (~building_mask))
        if rem_idx.size > 0:
            for i, rp in enumerate(roof_planes):
                oid = roof_idx_to_obj[i]
                r_pts = pts[rp.point_indices]
                xmin, ymin = np.min(r_pts[:, 0]), np.min(r_pts[:, 1])
                xmax, ymax = np.max(r_pts[:, 0]), np.max(r_pts[:, 1])

                cand_sub = rem_idx[
                    (pts[rem_idx, 0] >= xmin)
                    & (pts[rem_idx, 0] <= xmax)
                    & (pts[rem_idx, 1] >= ymin)
                    & (pts[rem_idx, 1] <= ymax)
                ]
                if cand_sub.size == 0:
                    continue

                # Plane Z at candidate XY
                nz = float(rp.normal[2])
                if abs(nz) < 0.2:
                    continue
                z_plane = -(rp.normal[0] * pts[cand_sub, 0] + rp.normal[1] * pts[cand_sub, 1] + rp.d) / nz
                dz = pts[cand_sub, 2] - z_plane

                # Must sit directly above the roof plane (not down in a courtyard!)
                above_ok = (dz >= cfg.clutter_min_dz_m) & (dz <= cfg.clutter_max_dz_m)
                if not np.any(above_ok):
                    continue
                cand_sub = cand_sub[above_ok]
                dz_sub = dz[above_ok]

                # Must be horizontally close to actual roof points (excludes interior courtyard holes!)
                r_xy_tree = cKDTree(r_pts[:, :2])
                xy_dists, _ = r_xy_tree.query(pts[cand_sub, :2], k=1, distance_upper_bound=cfg.clutter_xy_tol_m)
                near_roof = np.isfinite(xy_dists)
                # Exclude tall overhanging tree foliage; compact low-profile rooftop
                # fixtures (water tanks, AC units, parapets) at dz <= 2.2 m on a verified
                # roof plane naturally exhibit 3D box-corner scattering.
                not_foliage = (dz_sub <= 2.2) | (geom.scattering[cand_sub] <= cfg.clutter_max_scattering)
                if veg_semantic_prior is not None:
                    not_foliage &= (np.asarray(veg_semantic_prior, dtype=np.float32)[cand_sub] < 0.70)

                clutter_pts = cand_sub[near_roof & not_foliage]
                if clutter_pts.size == 0:
                    continue

                # Check footprint bound so a giant unmodeled blob isn't blindly swallowed
                c_area = float(np.ptp(pts[clutter_pts, 0]) * np.ptp(pts[clutter_pts, 1])) if clutter_pts.size >= 3 else 0.0
                if c_area <= cfg.clutter_max_footprint_m2:
                    building_mask[clutter_pts] = True
                    component_type[clutter_pts] = COMP_ROOFTOP_CLUTTER
                    building_id[clutter_pts] = oid
                    structural_conf[clutter_pts] = 0.72
                    building_instances[oid - 1].clutter_point_count += int(clutter_pts.size)
                    clutter_total += int(clutter_pts.size)

    diagnostics = {
        "fine_pca_radius_m": geom.fine_radius_m,
        "coarse_pca_radius_m": geom.coarse_radius_m,
        "roof_plane_count": len(roof_planes),
        "facade_count": len(facades),
        "boundary_wall_count": len(boundary_walls),
        "rejected_vertical_primitives": rejected_verticals,
        "building_instance_count": len(building_instances),
        "building_type_counts": {
            t: sum(1 for b in building_instances if b.object_type == t)
            for t in sorted({b.object_type for b in building_instances})
        },
        "roof_point_count": int(np.sum(component_type == COMP_ROOF)),
        "facade_point_count": int(np.sum(component_type == COMP_FACADE)),
        "boundary_wall_point_count": int(np.sum(component_type == COMP_BOUNDARY_WALL)),
        "rooftop_clutter_point_count": int(clutter_total),
        "total_building_points": int(np.sum(building_mask)),
    }

    return BuildingStructureResult(
        geometry=geom,
        planes=roof_planes,
        facades=facades,
        boundary_walls=boundary_walls,
        building_instances=building_instances,
        building_mask=building_mask,
        component_type=component_type,
        building_id=building_id,
        structural_confidence=structural_conf,
        diagnostics=diagnostics,
    )
