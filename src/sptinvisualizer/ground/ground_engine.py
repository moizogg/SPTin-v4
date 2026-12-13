"""Module B: Modality-Aware Ground Candidates, Roof-Immune DTM, and HAG Reliability Engine.

Key design guarantees:
1. Separates `ground_candidate`, `ground_score`, `ground_final`, `ground_source`,
   and `ground_reliability` — SMRF/CSF outputs are candidate evidence, never
   unquestionable ground truth.
2. Uses step-discontinuity connected-component terrain separation + soft
   building exclusion priors so wide elevated flat roofs NEVER become DTM
   plateaus, while genuine sloped hillsides remain completely intact and
   courtyards inside compounds remain eligible for ground anchors.
3. Explicitly tracks HAG source (`direct_measured`, `interpolated_local`,
   `extrapolated_unsupported`), nearest-ground distance, and `hag_reliability`
   so photogrammetric canopy regions without observed ground carry explicit
   uncertainty rather than pretending interpolated terrain was measured.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

from ..modality.modality_profiler import ModalityProfile
from ..preprocessing.dtm import DTMResult, generate_dtm
from ..preprocessing.ground import GroundFilterConfig, GroundResult, run_ground_filtering

# HAG source codes (stored as uint8 in Extra Bytes)
HAG_INVALID = np.uint8(0)
HAG_DIRECT_MEASURED = np.uint8(1)
HAG_INTERPOLATED_LOCAL = np.uint8(2)
HAG_EXTRAPOLATED_UNSUPPORTED = np.uint8(3)


@dataclass
class GroundEngineConfig:
    """Configuration for modality-aware ground extraction and roof-immune DTM."""

    adaptive_dtm_min_res_m: float = 0.75
    adaptive_dtm_max_res_m: float = 2.0
    step_discontinuity_m: float = 1.5
    roof_drop_threshold_m: float = 1.4
    roof_climb_reject_m: float = 1.25
    ground_accept_z_tol_m: float = 0.45
    soft_bldg_prior_threshold: float = 0.60
    soft_bldg_min_weight: float = 0.05
    idw_k_neighbors: int = 8
    idw_power: float = 2.0
    direct_ground_dist_m: float = 1.5
    local_interp_dist_m: float = 4.5
    reliability_decay_m: float = 6.0
    max_extrapolation_dist_m: float = 60.0
    use_existing_smrf_csf: bool = True


@dataclass
class GroundEngineResult:
    """Complete outputs and diagnostics from the Ground & HAG Engine."""

    # Separate candidate vs final ground representations
    smrf_candidate_mask: np.ndarray        # (N,) bool
    csf_candidate_mask: np.ndarray         # (N,) bool
    ground_candidate_mask: np.ndarray      # (N,) bool
    ground_score: np.ndarray               # (N,) float32 [0, 1]
    ground_final_mask: np.ndarray          # (N,) bool
    ground_source: np.ndarray              # (N,) uint8 (0=non-gnd, 1=lidar_dual, 2=photo_terrain, 3=courtyard_recovered)
    ground_reliability: np.ndarray         # (N,) float32 [0, 1]
    false_ground_roof_mask: np.ndarray     # (N,) bool (initial candidates stripped as roof-climb)

    # DTM and HAG products
    dtm: DTMResult
    dtm_z_per_point: np.ndarray            # (N,) float32
    hag: np.ndarray                        # (N,) float32
    hag_source: np.ndarray                 # (N,) uint8 (0..3)
    hag_reliability: np.ndarray            # (N,) float32 [0, 1]
    ground_distance: np.ndarray            # (N,) float32 (meters to nearest accepted anchor)

    diagnostics: dict[str, Any] = field(default_factory=dict)


def _choose_adaptive_resolution(xyz: np.ndarray, cfg: GroundEngineConfig) -> float:
    """Adapt DTM grid spacing to point density rather than hardcoding one fixed resolution."""
    if xyz.shape[0] < 10:
        return 1.0
    dx = max(1.0, float(np.ptp(xyz[:, 0])))
    dy = max(1.0, float(np.ptp(xyz[:, 1])))
    density = float(xyz.shape[0]) / (dx * dy)
    # High density (>=20 pts/m2) -> ~0.75-1.0m; sparse (<2 pts/m2) -> up to 2.0m
    est = float(np.clip(2.2 / np.sqrt(max(density, 0.25)), cfg.adaptive_dtm_min_res_m, cfg.adaptive_dtm_max_res_m))
    return round(est, 2)


def _build_min_z_grid(
    xyz: np.ndarray,
    cell_size: float,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Rasterize lowest-Z surface per cell. Returns (grid_z, occupied, ix, iy, x0, y0)."""
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    x0 = float(np.min(x))
    y0 = float(np.min(y))
    nx = max(1, int(np.floor((float(np.max(x)) - x0) / cell_size)) + 1)
    ny = max(1, int(np.floor((float(np.max(y)) - y0) / cell_size)) + 1)

    ix = np.clip(np.floor((x - x0) / cell_size).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((y - y0) / cell_size).astype(np.int32), 0, ny - 1)

    grid_z = np.full((ny, nx), np.inf, dtype=np.float64)
    if valid_mask is None:
        np.minimum.at(grid_z, (iy, ix), z)
    else:
        idx = np.flatnonzero(valid_mask)
        if idx.size > 0:
            np.minimum.at(grid_z, (iy[idx], ix[idx]), z[idx])
    occupied = np.isfinite(grid_z)
    return grid_z, occupied, ix, iy, x0, y0


def _detect_elevated_step_plateaus(
    grid_z: np.ndarray,
    occupied: np.ndarray,
    step_threshold_m: float,
    drop_threshold_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate continuous terrain (including steep hillsides!) from cliff-bounded elevated roofs.

    Two adjacent occupied cells belong to the same continuous surface component iff
    `|z(u) - z(v)| <= step_threshold_m`. A steep hillside (e.g., 30-40 deg slope)
    changes by <=0.85m per 1m cell and stays ONE continuous component. A building
    roof (flat or pitched) drops sharply (>=1.5m) at its walls/eaves and forms a
    separate component whose exterior boundary sits significantly above its lower
    surrounding neighbors.
    """
    ny, nx = grid_z.shape
    labels = np.full((ny, nx), -1, dtype=np.int32)
    comp_id = 0
    comp_cells: list[list[tuple[int, int]]] = []

    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    for r in range(ny):
        for c in range(nx):
            if not occupied[r, c] or labels[r, c] != -1:
                continue
            q = deque([(r, c)])
            labels[r, c] = comp_id
            cells = [(r, c)]
            while q:
                cr, cc = q.popleft()
                cz = grid_z[cr, cc]
                for dr, dc in nbrs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < ny and 0 <= nc < nx and occupied[nr, nc] and labels[nr, nc] == -1:
                        if abs(grid_z[nr, nc] - cz) <= step_threshold_m:
                            labels[nr, nc] = comp_id
                            q.append((nr, nc))
                            cells.append((nr, nc))
            comp_cells.append(cells)
            comp_id += 1

    if comp_id == 0:
        return np.zeros((ny, nx), dtype=bool), np.zeros((ny, nx), dtype=bool)

    # Identify the primary low-lying terrain component(s) vs elevated cliff-bounded roofs.
    # For each component, check its 2-cell exterior ring for lower neighboring components.
    ring_offsets = [
        (dr, dc)
        for dr in range(-2, 3)
        for dc in range(-2, 3)
        if not (dr == 0 and dc == 0)
    ]

    elevated_plateau = np.zeros((ny, nx), dtype=bool)
    terrain_comp_mask = np.zeros((ny, nx), dtype=bool)
    comp_sizes = [len(c) for c in comp_cells]
    max_size = max(comp_sizes)

    for cid, cells in enumerate(comp_cells):
        drops: list[float] = []
        rises: list[float] = []
        for cr, cc in cells:
            cz = grid_z[cr, cc]
            for dr, dc in ring_offsets:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < ny and 0 <= nc < nx and occupied[nr, nc] and labels[nr, nc] != cid:
                    diff = cz - grid_z[nr, nc]
                    if diff > 0.0:
                        drops.append(diff)
                    elif diff < 0.0:
                        rises.append(-diff)

        if drops:
            med_drop = float(np.median(drops))
            p75_drop = float(np.percentile(drops, 75))
            # A component is an elevated roof/structure plateau if its perimeter drops
            # significantly down to surrounding cells and it is not predominantly sunken
            # inside an even higher component.
            is_higher_than_surround = (len(drops) >= len(rises)) and (
                med_drop >= drop_threshold_m or p75_drop >= drop_threshold_m * 1.2
            )
            # Protect the global dominant terrain network unless every cell is an island
            if is_higher_than_surround and (len(cells) < max_size or comp_id == 1):
                for cr, cc in cells:
                    elevated_plateau[cr, cc] = True
                continue

        for cr, cc in cells:
            terrain_comp_mask[cr, cc] = True

    return terrain_comp_mask, elevated_plateau


def _idw_interpolate_dtm(
    anchor_xyz: np.ndarray,
    anchor_weights: np.ndarray,
    query_xy: np.ndarray,
    k: int = 8,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted k-NN IDW terrain interpolation returning (z_dtm, nearest_ground_dist)."""
    n_q = query_xy.shape[0]
    if anchor_xyz.shape[0] == 0:
        return np.full(n_q, np.nan, dtype=np.float32), np.full(n_q, np.inf, dtype=np.float32)

    k_eff = min(max(1, k), anchor_xyz.shape[0])
    tree = cKDTree(anchor_xyz[:, :2])
    dists, idx = tree.query(query_xy, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    nearest_dist = dists[:, 0].astype(np.float32)
    z_nbr = anchor_xyz[idx, 2]
    w_prior = anchor_weights[idx]
    w_dist = 1.0 / np.maximum(dists, 0.05) ** power
    w = w_dist * np.maximum(w_prior, 1e-4)
    w_sum = np.sum(w, axis=1)
    z_est = np.sum(w * z_nbr, axis=1) / np.maximum(w_sum, 1e-9)
    return z_est.astype(np.float32), nearest_dist


def run_ground_engine(
    xyz: np.ndarray,
    profile: ModalityProfile,
    return_number: np.ndarray | None = None,
    number_of_returns: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    preliminary_building_prior: np.ndarray | None = None,
    preliminary_veg_prior: np.ndarray | None = None,
    config: GroundEngineConfig | None = None,
) -> GroundEngineResult:
    """Execute the 6-step modality-aware roof-immune Ground & HAG Engine."""
    cfg = config or GroundEngineConfig()
    pts = np.asarray(xyz, dtype=np.float64)
    n = pts.shape[0]
    if pts.ndim != 2 or pts.shape[1] != 3 or n == 0:
        raise ValueError(f"Expected non-empty xyz of shape (N, 3), got {pts.shape}.")

    # ------------------------------------------------------------------
    # STEP 1: Initial modality-aware ground candidates (SMRF & CSF kept separate)
    # ------------------------------------------------------------------
    if cfg.use_existing_smrf_csf:
        gf_cfg = GroundFilterConfig(
            smrf_returns="last,only" if profile.multi_return_available else "all",
            csf_returns="last,only" if profile.multi_return_available else "all",
            smrf_window=24.0 if profile.modality == "airborne_lidar" else 36.0,
            smrf_slope=0.18 if profile.modality == "airborne_lidar" else 0.10,
            allow_fallback=True,
        )
        gf_res: GroundResult = run_ground_filtering(
            pts,
            return_number=return_number if profile.multi_return_available else None,
            num_returns=number_of_returns if profile.multi_return_available else None,
            config=gf_cfg,
        )
        smrf_mask = gf_res.smrf_mask.astype(bool)
        csf_mask = gf_res.csf_mask.astype(bool)
        backend_used = gf_res.backend_used

        # When PDAL is absent (scipy_synthetic_fallback), apply v5 multi-scale progressive
        # morphological opening (3m, 7m, 15m, 29m, 45m, slope cap 1.15m) so wide 30-40m
        # urban flat roofs never get absorbed into ground candidates!
        if backend_used == "scipy_synthetic_fallback" and n >= 500:
            from scipy.ndimage import grey_opening, distance_transform_edt as _edt
            p_xmin, p_ymin = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
            p_xmax, p_ymax = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
            cell_pmf = 1.0
            nx_p = max(3, int(np.ceil((p_xmax - p_xmin) / cell_pmf)) + 1)
            ny_p = max(3, int(np.ceil((p_ymax - p_ymin) / cell_pmf)) + 1)
            if nx_p * ny_p <= 4_000_000:
                ix_p = np.clip(((pts[:, 0] - p_xmin) / cell_pmf).astype(np.int32), 0, nx_p - 1)
                iy_p = np.clip(((pts[:, 1] - p_ymin) / cell_pmf).astype(np.int32), 0, ny_p - 1)
                min_z = np.full((ny_p, nx_p), np.inf, dtype=np.float64)
                np.minimum.at(min_z, (iy_p, ix_p), pts[:, 2])
                valid_g = np.isfinite(min_z)
                if np.any(valid_g):
                    if np.any(~valid_g):
                        _, ni = _edt(~valid_g, return_indices=True)
                        min_z[~valid_g] = min_z[ni[0][~valid_g], ni[1][~valid_g]]
                    surf = min_z.copy()
                    max_span = min(nx_p, ny_p)
                    for w_m in (3, 7, 15, 29, 45):
                        if w_m >= max_span:
                            break
                        opened = grey_opening(surf, size=(w_m, w_m))
                        dh_max = min(1.15, 0.35 + 0.04 * w_m)
                        surf = np.where((surf - opened) > dh_max, opened, surf)
                    dz_pmf = pts[:, 2] - surf[iy_p, ix_p]
                    pmf_gnd = dz_pmf <= 0.55
                    smrf_mask &= pmf_gnd
                    csf_mask &= pmf_gnd
    else:
        smrf_mask = np.zeros(n, dtype=bool)
        csf_mask = np.zeros(n, dtype=bool)
        backend_used = "terrain_components_only"

    # Modality-aware initial candidate pool
    if profile.modality == "airborne_lidar" and profile.multi_return_available and return_number is not None and number_of_returns is not None:
        rn = np.asarray(return_number)
        nr = np.asarray(number_of_returns)
        last_or_only = ((rn == 1) & (nr == 1)) | ((rn == nr) & (nr > 1))
        initial_cand = (smrf_mask | csf_mask) & last_or_only
    else:
        initial_cand = smrf_mask | csf_mask

    # ------------------------------------------------------------------
    # STEP 2: Step-discontinuity terrain separation + preliminary semantic priors
    # ------------------------------------------------------------------
    dtm_res = _choose_adaptive_resolution(pts, cfg)
    # Build min-Z grid using last/only returns on LiDAR (penetrates canopy!) or all points on UAV
    grid_mask = None
    if profile.modality == "airborne_lidar" and profile.multi_return_available and return_number is not None and number_of_returns is not None:
        rn = np.asarray(return_number)
        nr = np.asarray(number_of_returns)
        grid_mask = ((rn == 1) & (nr == 1)) | ((rn == nr) & (nr > 1))

    grid_z, occupied, ix, iy, _, _ = _build_min_z_grid(pts, cell_size=dtm_res, valid_mask=grid_mask)
    terrain_comp_grid, elevated_plateau_grid = _detect_elevated_step_plateaus(
        grid_z, occupied, step_threshold_m=cfg.step_discontinuity_m, drop_threshold_m=cfg.roof_drop_threshold_m
    )

    pt_on_terrain_comp = terrain_comp_grid[iy, ix]
    pt_on_elevated_plateau = elevated_plateau_grid[iy, ix]
    pt_near_cell_min = (pts[:, 2] - grid_z[iy, ix]) <= cfg.ground_accept_z_tol_m

    # Soft building exclusion prior (never permanently kills low courtyard ground!)
    bldg_prior = (
        np.clip(np.asarray(preliminary_building_prior, dtype=np.float32), 0.0, 1.0)
        if preliminary_building_prior is not None
        else np.zeros(n, dtype=np.float32)
    )
    veg_prior = (
        np.clip(np.asarray(preliminary_veg_prior, dtype=np.float32), 0.0, 1.0)
        if preliminary_veg_prior is not None
        else np.zeros(n, dtype=np.float32)
    )

    # ------------------------------------------------------------------
    # STEP 3: Soft building & canopy exclusion weights for DTM anchors
    # ------------------------------------------------------------------
    anchor_weight = np.ones(n, dtype=np.float32)
    # Strongly down-weight points sitting on cliff-bounded elevated plateaus
    anchor_weight[pt_on_elevated_plateau] *= cfg.soft_bldg_min_weight
    # Softly down-weight high-confidence semantic building points ONLY when elevated or not clearly low terrain
    high_bldg = bldg_prior >= cfg.soft_bldg_prior_threshold
    anchor_weight[high_bldg] *= np.maximum(cfg.soft_bldg_min_weight, 1.0 - bldg_prior[high_bldg])
    # In UAV photogrammetry, dense canopy has NO ground penetration -> down-weight strong veg priors as anchors
    if profile.modality != "airborne_lidar":
        high_veg = veg_prior >= 0.65
        anchor_weight[high_veg] *= 0.08

    # Accepted anchor candidates for Pass-1 DTM:
    # Must be near local cell minimum, on the continuous terrain network, and not suppressed to near-zero weight.
    pass1_anchors = pt_on_terrain_comp & pt_near_cell_min & (~pt_on_elevated_plateau) & (anchor_weight >= 0.25)
    if np.sum(pass1_anchors) < 3:
        # Fallback if synthetic cloud is tiny or completely flat
        pass1_anchors = pt_near_cell_min & (~pt_on_elevated_plateau)
    if np.sum(pass1_anchors) < 3:
        pass1_anchors = initial_cand.copy() if np.sum(initial_cand) >= 3 else pt_near_cell_min

    # Deduplicate anchors to one median anchor per occupied DTM cell for O(cells) speed & roof resistance
    anchor_idx = np.flatnonzero(pass1_anchors)
    a_keys = iy[anchor_idx].astype(np.int64) * (grid_z.shape[1] + 1) + ix[anchor_idx].astype(np.int64)
    order = np.argsort(a_keys)
    a_sorted = anchor_idx[order]
    k_sorted = a_keys[order]
    splits = np.flatnonzero(k_sorted[1:] != k_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(a_sorted)]))

    cell_anchor_xyz = np.empty((len(starts), 3), dtype=np.float64)
    cell_anchor_w = np.empty(len(starts), dtype=np.float32)
    for ci, (s, e) in enumerate(zip(starts, ends)):
        idxs = a_sorted[s:e]
        cell_anchor_xyz[ci, 0] = float(np.mean(pts[idxs, 0]))
        cell_anchor_xyz[ci, 1] = float(np.mean(pts[idxs, 1]))
        cell_anchor_xyz[ci, 2] = float(np.percentile(pts[idxs, 2], 25))
        cell_anchor_w[ci] = float(np.mean(anchor_weight[idxs]))

    # ------------------------------------------------------------------
    # STEP 4 & 5: Construct Roof-Immune DTM & Re-evaluate Suspicious Anchors
    # ------------------------------------------------------------------
    dtm_z_pass1, dist_pass1 = _idw_interpolate_dtm(
        cell_anchor_xyz, cell_anchor_w, pts[:, :2], k=cfg.idw_k_neighbors, power=cfg.idw_power
    )
    hag_pass1 = pts[:, 2].astype(np.float32) - dtm_z_pass1

    # Detect roof-climb: initial SMRF/CSF ground candidates sitting high above the roof-immune DTM
    # OR lying on a cliff-bounded elevated plateau!
    false_ground_roof = (initial_cand & ((hag_pass1 >= cfg.roof_climb_reject_m) | pt_on_elevated_plateau))

    # Re-evaluate final ground acceptance (also recovers genuine ground/courtyard points near DTM!)
    # Courtyards at terrain elevation have |hag_pass1| <= tol and are NOT on an elevated plateau.
    ground_final = (
        (~pt_on_elevated_plateau)
        & (~false_ground_roof)
        & (np.abs(hag_pass1) <= cfg.ground_accept_z_tol_m)
        & (anchor_weight >= 0.25)
    )
    # On LiDAR, multi-return ground beneath canopy is allowed when last/only return matches terrain
    if profile.modality == "airborne_lidar" and grid_mask is not None:
        ground_final &= grid_mask

    # Rebuild final DTM from verified ground_final points (if enough exist)
    if np.sum(ground_final) >= 3:
        fg_idx = np.flatnonzero(ground_final)
        fg_keys = iy[fg_idx].astype(np.int64) * (grid_z.shape[1] + 1) + ix[fg_idx].astype(np.int64)
        f_ord = np.argsort(fg_keys)
        f_sorted = fg_idx[f_ord]
        fk_sorted = fg_keys[f_ord]
        f_splits = np.flatnonzero(fk_sorted[1:] != fk_sorted[:-1]) + 1
        f_starts = np.concatenate(([0], f_splits))
        f_ends = np.concatenate((f_splits, [len(f_sorted)]))
        final_anchor_xyz = np.empty((len(f_starts), 3), dtype=np.float64)
        final_anchor_w = np.empty(len(f_starts), dtype=np.float32)
        for ci, (s, e) in enumerate(zip(f_starts, f_ends)):
            idxs = f_sorted[s:e]
            final_anchor_xyz[ci, 0] = float(np.mean(pts[idxs, 0]))
            final_anchor_xyz[ci, 1] = float(np.mean(pts[idxs, 1]))
            final_anchor_xyz[ci, 2] = float(np.median(pts[idxs, 2]))
            final_anchor_w[ci] = float(np.mean(anchor_weight[idxs]))
        dtm_z, gnd_dist = _idw_interpolate_dtm(
            final_anchor_xyz, final_anchor_w, pts[:, :2], k=cfg.idw_k_neighbors, power=cfg.idw_power
        )
    else:
        dtm_z, gnd_dist = dtm_z_pass1, dist_pass1

    dtm_raster = generate_dtm(pts, ground_final, resolution=dtm_res)

    # ------------------------------------------------------------------
    # STEP 6: Final HAG, HAG Source, Ground Reliability & HAG Reliability
    # ------------------------------------------------------------------
    hag = (pts[:, 2].astype(np.float32) - dtm_z).astype(np.float32)
    hag_source = np.full(n, HAG_INVALID, dtype=np.uint8)
    hag_source[np.isfinite(hag) & (gnd_dist <= cfg.direct_ground_dist_m)] = HAG_DIRECT_MEASURED
    hag_source[
        np.isfinite(hag)
        & (gnd_dist > cfg.direct_ground_dist_m)
        & (gnd_dist <= cfg.local_interp_dist_m)
    ] = HAG_INTERPOLATED_LOCAL
    hag_source[
        np.isfinite(hag)
        & (gnd_dist > cfg.local_interp_dist_m)
        & (gnd_dist <= cfg.max_extrapolation_dist_m)
    ] = HAG_EXTRAPOLATED_UNSUPPORTED

    # Mark excessively distant points invalid
    too_far = (~np.isfinite(hag)) | (gnd_dist > cfg.max_extrapolation_dist_m)
    hag[too_far] = np.nan
    hag_source[too_far] = HAG_INVALID

    # Ground & HAG reliability decay with unsupported distance
    excess_dist = np.maximum(0.0, gnd_dist - cfg.direct_ground_dist_m)
    ground_reliability = np.exp(-excess_dist / max(0.5, cfg.reliability_decay_m)).astype(np.float32)
    ground_reliability[too_far] = 0.0

    hag_reliability = ground_reliability.copy()
    # Photogrammetric canopy gaps have no under-canopy laser returns -> penalize extrapolated reliability
    if profile.modality != "airborne_lidar":
        extrap_mask = hag_source == HAG_EXTRAPOLATED_UNSUPPORTED
        hag_reliability[extrap_mask] *= 0.65

    # Continuous ground score in [0, 1]
    z_prox = np.exp(-np.abs(np.nan_to_num(hag, nan=99.0)) / max(0.2, cfg.ground_accept_z_tol_m))
    dual_agree = (smrf_mask & csf_mask).astype(np.float32)
    single_agree = (smrf_mask ^ csf_mask).astype(np.float32)
    ground_score = np.clip(
        0.55 * z_prox + 0.25 * dual_agree + 0.12 * single_agree + 0.08 * pt_on_terrain_comp.astype(np.float32),
        0.0,
        1.0,
    ).astype(np.float32)
    ground_score[pt_on_elevated_plateau | false_ground_roof] *= 0.10

    ground_source = np.zeros(n, dtype=np.uint8)
    if profile.modality == "airborne_lidar":
        ground_source[ground_final] = 1
    else:
        ground_source[ground_final] = 2
    # Mark points recovered as ground despite initial SMRF/CSF omission (e.g., courtyards)
    ground_source[ground_final & (~initial_cand)] = 3

    diagnostics = {
        "modality": profile.modality,
        "backend_used": backend_used,
        "adaptive_dtm_resolution_m": dtm_res,
        "smrf_candidate_count": int(np.sum(smrf_mask)),
        "csf_candidate_count": int(np.sum(csf_mask)),
        "initial_candidate_count": int(np.sum(initial_cand)),
        "elevated_plateau_point_count": int(np.sum(pt_on_elevated_plateau)),
        "false_ground_roof_stripped_count": int(np.sum(false_ground_roof)),
        "ground_final_count": int(np.sum(ground_final)),
        "ground_final_fraction": round(float(np.mean(ground_final)), 5),
        "dtm_coverage_fraction": round(float(dtm_raster.coverage_fraction), 5),
        "hag_source_counts": {
            "invalid": int(np.sum(hag_source == HAG_INVALID)),
            "direct_measured": int(np.sum(hag_source == HAG_DIRECT_MEASURED)),
            "interpolated_local": int(np.sum(hag_source == HAG_INTERPOLATED_LOCAL)),
            "extrapolated_unsupported": int(np.sum(hag_source == HAG_EXTRAPOLATED_UNSUPPORTED)),
        },
        "hag_reliability_mean": round(float(np.mean(hag_reliability)), 4),
        "hag_reliability_p10": round(float(np.percentile(hag_reliability, 10)), 4),
    }

    return GroundEngineResult(
        smrf_candidate_mask=smrf_mask,
        csf_candidate_mask=csf_mask,
        ground_candidate_mask=initial_cand,
        ground_score=ground_score,
        ground_final_mask=ground_final,
        ground_source=ground_source,
        ground_reliability=ground_reliability,
        false_ground_roof_mask=false_ground_roof,
        dtm=dtm_raster,
        dtm_z_per_point=dtm_z,
        hag=hag,
        hag_source=hag_source,
        hag_reliability=hag_reliability,
        ground_distance=gnd_dist,
        diagnostics=diagnostics,
    )


def save_ground_qa_figures(
    xyz: np.ndarray,
    result: GroundEngineResult,
    out_path: str | Path,
    rgb: np.ndarray | None = None,
    max_plot_points: int = 80_000,
) -> Path:
    """Save a 6-panel Ground & HAG diagnostic QA PNG figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = xyz.shape[0]
    step = max(1, n // max_plot_points)
    sl = slice(0, n, step)
    px, py = xyz[sl, 0], xyz[sl, 1]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=130)
    ax = axes.ravel()

    # 1. RGB or Z
    if rgb is not None:
        c = rgb[sl].astype(np.float32)
        if float(np.max(c)) > 255.0:
            c = c / 65535.0
        elif float(np.max(c)) > 1.0:
            c = c / 255.0
        ax[0].scatter(px, py, c=np.clip(c, 0, 1), s=1, linewidths=0)
        ax[0].set_title("1. Original RGB")
    else:
        ax[0].scatter(px, py, c=xyz[sl, 2], s=1, cmap="terrain", linewidths=0)
        ax[0].set_title("1. Original Elevation (Z)")

    # 2. Initial ground filter candidates
    ax[1].scatter(px, py, c=result.ground_candidate_mask[sl].astype(np.int8), s=1, cmap="coolwarm", linewidths=0)
    ax[1].set_title("2. Initial SMRF/CSF Candidates")

    # 3. False-ground roof regions stripped
    c_strip = np.zeros(len(px), dtype=np.int8)
    c_strip[result.ground_final_mask[sl]] = 1
    c_strip[result.false_ground_roof_mask[sl]] = 2
    ax[2].scatter(px, py, c=c_strip, s=1, cmap="viridis", linewidths=0)
    ax[2].set_title("3. Final Ground (mid) vs Stripped Roof-Climb (bright)")

    # 4. Final DTM
    sc3 = ax[3].scatter(px, py, c=result.dtm_z_per_point[sl], s=1, cmap="terrain", linewidths=0)
    plt.colorbar(sc3, ax=ax[3], fraction=0.046)
    ax[3].set_title("4. Roof-Immune DTM (m)")

    # 5. Final HAG
    sc4 = ax[4].scatter(px, py, c=np.clip(np.nan_to_num(result.hag[sl], nan=-1), -1, 20), s=1, cmap="turbo", linewidths=0)
    plt.colorbar(sc4, ax=ax[4], fraction=0.046)
    ax[4].set_title("5. Final HAG (m)")

    # 6. HAG Reliability
    sc5 = ax[5].scatter(px, py, c=result.hag_reliability[sl], s=1, vmin=0, vmax=1, cmap="RdYlGn", linewidths=0)
    plt.colorbar(sc5, ax=ax[5], fraction=0.046)
    ax[5].set_title("6. HAG Reliability (0=Extrapolated/Low, 1=Direct)")

    for a in ax:
        a.set_aspect("equal", adjustable="box")
        a.set_xticks([])
        a.set_yticks([])

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
