"""Phase 4 & 5: Standardized Expert Interface, Modality-Aware Vegetation Evidence,
and Shared Evidence Table for Confidence-Aware ASPRS Classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..buildings.building_structure import BuildingStructureResult, COMP_BOUNDARY_WALL, COMP_FACADE, COMP_ROOF, MultiScaleGeometry
from ..ground.ground_engine import GroundEngineResult
from ..modality.modality_profiler import FeatureContract, ModalityProfile
from ..structural.vegetation_evidence import compute_superpoint_vegetation_evidence, compute_visible_rgb_indices, normalize_rgb

# Canonical shared score channels: [0: Unclassified, 1: Ground, 2: Vegetation, 3: Building]
CH_UNCLASSIFIED = 0
CH_GROUND = 1
CH_VEGETATION = 2
CH_BUILDING = 3
NUM_EVIDENCE_CHANNELS = 4

# Standard feature contracts for known SPTinVisualizer experts
DEFAULT_EXPERT_CONTRACTS: tuple[FeatureContract, ...] = (
    FeatureContract(
        expert_name="flair_rgb_2d",
        required_features=("xyz", "rgb"),
        supported_modalities=("uav_photogrammetry", "airborne_lidar", "unknown"),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="IGNF/FLAIR-INC ResNet34-UNet 2D BEV RGB semantic segmentation.",
    ),
    FeatureContract(
        expert_name="fractal_lidarhd_3d",
        required_features=("xyz", "rgb", "intensity", "multi_return"),
        supported_modalities=("airborne_lidar",),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="IGNF/FRACTAL-LidarHD RandLA-Net trained on airborne multi-return LiDAR (uses intensity/returns/NIR).",
    ),
    FeatureContract(
        expert_name="dales_spt_3d",
        required_features=("xyz", "intensity", "multi_return"),
        supported_modalities=("airborne_lidar",),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="DALES Superpoint Transformer trained on airborne multi-return LiDAR.",
    ),
    FeatureContract(
        expert_name="nir_canopy_expert",
        required_features=("xyz", "nir"),
        supported_modalities=("airborne_lidar",),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="Requires genuine measured NIR channel; strictly blocked when NIR is absent.",
    ),
    FeatureContract(
        expert_name="building_structure_3d",
        required_features=("xyz", "hag"),
        supported_modalities=("airborne_lidar", "uav_photogrammetry", "unknown"),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="Sensor-agnostic multi-orientation 3D roof, facade, and boundary wall engine.",
    ),
    FeatureContract(
        expert_name="modality_vegetation_evidence",
        required_features=("xyz", "hag"),
        supported_modalities=("airborne_lidar", "uav_photogrammetry", "unknown"),
        allow_as_auxiliary_out_of_domain=False,
        domain_notes="Modality-aware 3D scattering/roughness + weak auxiliary visible RGB vegetation cues.",
    ),
)


@dataclass
class ExpertOutput:
    """Uniform output interface returned by every semantic or structural expert."""

    class_scores: np.ndarray              # (N, 4) float32 [Unclassified, Ground, Veg, Building]
    valid_mask: np.ndarray                # (N,) bool
    feature_compatibility: dict[str, Any]
    expert_name: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    aux_arrays: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class SharedEvidenceTable:
    """Common per-point evidence representation ready for superpoint CRF/graph-cut refinement."""

    combined_scores: np.ndarray           # (N, 4) float32
    ground_score: np.ndarray              # (N,) float32
    hag: np.ndarray                       # (N,) float32
    hag_reliability: np.ndarray           # (N,) float32
    building_structural_conf: np.ndarray  # (N,) float32
    building_id: np.ndarray               # (N,) int32
    building_component: np.ndarray        # (N,) uint8
    veg_evidence_score: np.ndarray        # (N,) float32
    expert_disagreement: np.ndarray       # (N,) float32
    boundary_indicator: np.ndarray        # (N,) bool
    modality: str
    active_experts: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    exg: np.ndarray | None = None
    fence_mask: np.ndarray | None = None
    flair_veg: np.ndarray | None = None
    dales_bldg: np.ndarray | None = None
    dales_veg: np.ndarray | None = None
    flair_bldg: np.ndarray | None = None
    is_mret: np.ndarray | None = None
    multi_return_available: bool = False


def dales_probs_to_expert_output(
    dales_probs: np.ndarray,
    modality: str = "uav_photogrammetry",
) -> ExpertOutput:
    """Convert (N, 8) DALES SPT-2 class probabilities into a 4-channel ExpertOutput.

    DALES 8-class channel order (verified in dales_spt.py):
        0=ground, 1=vegetation, 2=cars, 3=trucks,
        4=power_lines (ignored), 5=fences, 6=poles, 7=buildings
    """
    p = np.asarray(dales_probs, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] < 8:
        raise ValueError(f"Expected dales_probs shape (N, 8), got {p.shape}")
    n = p.shape[0]
    scores = np.zeros((n, NUM_EVIDENCE_CHANNELS), dtype=np.float32)
    scores[:, CH_GROUND] = np.clip(p[:, 0], 0.0, 1.0)
    scores[:, CH_VEGETATION] = np.clip(p[:, 1], 0.0, 1.0)
    scores[:, CH_BUILDING] = np.clip(p[:, 7], 0.0, 1.0)
    known = np.clip(scores[:, CH_GROUND] + scores[:, CH_VEGETATION] + scores[:, CH_BUILDING], 0.0, 1.0)
    scores[:, CH_UNCLASSIFIED] = 1.0 - known
    valid = np.all(np.isfinite(p[:, [0, 1, 7]]), axis=1) & ((scores[:, CH_GROUND] + scores[:, CH_VEGETATION] + scores[:, CH_BUILDING]) > 1e-4)
    return ExpertOutput(
        class_scores=scores,
        valid_mask=valid,
        feature_compatibility={"modality": modality, "source": "spt-2_dales.ckpt", "wire_override": False},
        expert_name="dales_spt_3d",
        diagnostics={
            "valid_points": int(np.sum(valid)),
            "mean_p_bldg": round(float(np.mean(scores[valid, CH_BUILDING])) if np.any(valid) else 0.0, 4),
            "mean_p_veg": round(float(np.mean(scores[valid, CH_VEGETATION])) if np.any(valid) else 0.0, 4),
        },
        aux_arrays={"p_fence": np.clip(p[:, 5], 0.0, 1.0).astype(np.float32)},
    )


def compute_modality_vegetation_evidence(
    xyz: np.ndarray,
    geom: MultiScaleGeometry,
    ground_res: GroundEngineResult,
    profile: ModalityProfile,
    rgb: np.ndarray | None = None,
    return_number: np.ndarray | None = None,
    number_of_returns: np.ndarray | None = None,
) -> ExpertOutput:
    """Compute modality-aware vegetation evidence without hard RGB greenness cutoffs.

    - Structural 3D scattering, roughness, and local height variation are primary cues,
      preserving dry/dusty/brown/shadowed tree crowns.
    - Visible RGB indices (ExG, GLI, VARI) act only as weak auxiliary evidence and are
      suppressed on high-planarity surfaces so green-painted flat roofs NEVER become vegetation.
    - Multi-return penetration evidence is used ONLY when `profile.multi_return_available` is True.
    """
    n = xyz.shape[0]
    scores = np.zeros((n, NUM_EVIDENCE_CHANNELS), dtype=np.float32)
    valid = (~ground_res.ground_final_mask) & np.isfinite(ground_res.hag)

    # Primary 3D volumetric scattering + roughness + normal dispersion cues
    scat_cue = np.clip((geom.scattering - 0.12) / 0.30, 0.0, 1.0)
    rough_cue = np.clip((geom.roughness - 0.06) / 0.30, 0.0, 1.0)
    zvar_cue = np.clip((geom.z_variation - 0.20) / 1.00, 0.0, 1.0)
    # Normal dispersion (1 - normal_consistency): HIGH on curved 2.5D photogrammetry tree shells,
    # NEAR ZERO on truly flat/pitched concrete roofs!
    ndisp_cue = np.clip((1.0 - geom.normal_consistency - 0.04) / 0.22, 0.0, 1.0)

    # V2.13 Verified Planar Sheet (flat OR pitched/corrugated roofs):
    # Catches pitched corrugated warehouse roofs (low scattering ~0.002, high normal consistency >= 0.965,
    # moderate planarity > 0.35) while rejecting rough/curved 2.5D tree crowns (scattering ~0.15+, lower nc).
    true_flat_plane = (
        ((geom.planarity > 0.62) & (geom.normal_consistency > 0.94))
        | ((geom.scattering < 0.045) & (geom.normal_consistency > 0.965) & (geom.planarity > 0.35))
    )
    planar_suppress = np.where(
        true_flat_plane,
        0.05,
        np.clip(1.0 - np.maximum(0.0, geom.planarity - 0.58) * 1.4 * geom.normal_consistency, 0.15, 1.0),
    ).astype(np.float32)
    linear_suppress = np.clip(1.0 - np.maximum(0.0, geom.linearity - 0.65) * 1.5, 0.25, 1.0)

    if profile.modality == "uav_photogrammetry":
        # UAV photogrammetry reconstructs the 2.5D outer canopy shell (low interior scattering,
        # high normal dispersion & local Z-variation). Combine volumetric + canopy-shell cues.
        shell_veg = (0.45 * ndisp_cue + 0.35 * zvar_cue + 0.20 * rough_cue) * linear_suppress
        vol_veg = (0.45 * scat_cue + 0.35 * rough_cue + 0.20 * zvar_cue) * planar_suppress * linear_suppress
        geom_veg = np.maximum(vol_veg, shell_veg * np.where(true_flat_plane, 0.05, 1.0))
    else:
        geom_veg = (0.48 * scat_cue + 0.32 * rough_cue + 0.20 * zvar_cue) * planar_suppress * linear_suppress

    # V9.2 proven ExG/ExGR + non-flat RGB vegetation cue (blocked ONLY on true flat roof planes!)
    rgb_cue = np.zeros(n, dtype=np.float32)
    exg_arr = np.zeros(n, dtype=np.float32)
    rgb_norm, rgb_ok, rgb_mode = normalize_rgb(rgb) if profile.rgb_available else (None, False, "disabled")
    if rgb_ok and rgb_norm is not None:
        r_c = rgb_norm[:, 0]
        g_c = rgb_norm[:, 1]
        b_c = rgb_norm[:, 2]
        s_rgb = np.maximum(r_c + g_c + b_c, 1e-6)
        rn, gn, bn = r_c / s_rgb, g_c / s_rgb, b_c / s_rgb
        exg_arr = (2.0 * gn - rn - bn).astype(np.float32)
        exgr = (exg_arr - (1.4 * rn - gn)).astype(np.float32)
        v9_green = ((exg_arr > 0.03) | (exgr > 0.015)) & (~true_flat_plane)
        rgb_cue = np.where(v9_green, 0.42, 0.0).astype(np.float32)

    # Multi-return canopy penetration cue (ONLY on verified airborne LiDAR!)
    ret_cue = np.zeros(n, dtype=np.float32)
    is_mret = np.zeros(n, dtype=bool)
    if profile.multi_return_available and return_number is not None and number_of_returns is not None:
        nr = np.asarray(number_of_returns, dtype=np.int32)
        is_mret = nr > 1
        ret_cue = is_mret.astype(np.float32)

    vertical_wall_nongreen = np.zeros(n, dtype=bool)
    if profile.modality == "airborne_lidar" and profile.multi_return_available:
        veg_score = np.clip(0.85 * geom_veg + 0.25 * ret_cue + 0.50 * rgb_cue, 0.0, 1.0)
    elif rgb_ok:
        # V9.2 additive multi-cue + dusty/brown 2.5D canopy shell support
        veg_score = np.clip(geom_veg + rgb_cue, 0.0, 1.0)
        # V9.2 planar non-green penalty: concrete/brick roofs & vertical masonry/mud walls get penalized
        planar_nongreen = (~is_mret) & (exg_arr < 0.01) & (geom.planarity > 0.45) & (geom.normal_consistency > 0.90)
        vertical_wall_nongreen = (
            (~is_mret)
            & (exg_arr < 0.012)
            & (np.abs(geom.normals[:, 2]) < 0.55)
            & (geom.planarity > 0.32)
            & (geom.scattering < 0.28)
        )
        veg_score = np.where(planar_nongreen, veg_score * 0.35, veg_score)
        veg_score = np.where(vertical_wall_nongreen, veg_score * 0.20, veg_score)
    else:
        veg_score = np.clip(geom_veg, 0.0, 1.0)

    # Pure v8 Stage-E Superpoint Vegetation Engine (1.5m 3D voxel superpoints:
    # PCA scattering + Z-roughness + CHM variance + shadow-safe ExG/GRVI/GLI + soft planarity penalty)
    v8_veg_pts = np.zeros(n, dtype=np.float32)
    if n >= 8:
        pts_v = np.asarray(xyz, dtype=np.float64)
        vx = np.floor((pts_v[:, 0] - np.min(pts_v[:, 0])) / 1.5).astype(np.int64)
        vy = np.floor((pts_v[:, 1] - np.min(pts_v[:, 1])) / 1.5).astype(np.int64)
        vz = np.floor((pts_v[:, 2] - np.min(pts_v[:, 2])) / 1.5).astype(np.int64)
        sy = int(np.max(vy)) + 2
        sz = int(np.max(vz)) + 2
        vkey = (vx * sy + vy) * sz + vz
        _, sp_ids = np.unique(vkey, return_inverse=True)
        n_sp = int(np.max(sp_ids)) + 1
        v8_res = compute_superpoint_vegetation_evidence(
            xyz=pts_v,
            superpoint_ids=sp_ids.astype(np.int32),
            n_superpoints=n_sp,
            hag=ground_res.hag,
            rgb=rgb if profile.rgb_available else None,
            return_number=return_number if profile.multi_return_available else None,
            number_of_returns=number_of_returns if profile.multi_return_available else None,
        )
        v8_veg_pts = v8_res.veg_evidence_score[sp_ids]
        # Suppress v8 veg on verified non-green single-return roof sheets AND non-green vertical masonry/mud walls
        # (never on green foliage, multi-return canopy tops, or curved/volumetric tree domes!)
        verified_roof_sheet = true_flat_plane & (~is_mret) & ((not rgb_ok) | (exg_arr < 0.06))
        v8_veg_pts = np.where(verified_roof_sheet, v8_veg_pts * 0.12, v8_veg_pts)
        if rgb_ok:
            v8_veg_pts = np.where(vertical_wall_nongreen, v8_veg_pts * 0.22, v8_veg_pts)
        veg_score = np.maximum(veg_score, v8_veg_pts)

    # Zero out ground points & negative HAG
    veg_score[~valid] = 0.0
    veg_score[np.nan_to_num(ground_res.hag, nan=-1.0) < 0.20] = 0.0

    scores[:, CH_VEGETATION] = veg_score.astype(np.float32)
    scores[:, CH_UNCLASSIFIED] = (1.0 - veg_score).astype(np.float32)

    return ExpertOutput(
        class_scores=scores,
        valid_mask=valid,
        feature_compatibility={
            "modality": profile.modality,
            "rgb_used_as_weak_aux": bool(rgb_ok),
            "rgb_mode": rgb_mode,
            "multi_return_used": bool(profile.multi_return_available),
            "v8_superpoint_veg": True,
        },
        expert_name="modality_vegetation_evidence",
        diagnostics={
            "mean_veg_score_non_ground": round(float(np.mean(veg_score[valid])) if np.any(valid) else 0.0, 4),
            "high_veg_score_count": int(np.sum(veg_score >= 0.45)),
        },
        aux_arrays={"exg": exg_arr, "is_mret": is_mret},
    )


def build_shared_evidence(
    profile: ModalityProfile,
    ground_res: GroundEngineResult,
    bldg_res: BuildingStructureResult,
    veg_expert: ExpertOutput,
    extra_experts: Sequence[ExpertOutput] = (),
) -> SharedEvidenceTable:
    """Combine modality-gated experts into a shared evidence table."""
    n = ground_res.hag.shape[0]
    combined = np.zeros((n, NUM_EVIDENCE_CHANNELS), dtype=np.float32)

    # Ground channel
    combined[:, CH_GROUND] = np.where(ground_res.ground_final_mask, np.maximum(0.75, ground_res.ground_score), ground_res.ground_score * 0.25)
    # Building channel from 3D structure engine
    combined[:, CH_BUILDING] = bldg_res.structural_confidence
    # Vegetation channel from modality vegetation evidence
    combined[:, CH_VEGETATION] = veg_expert.class_scores[:, CH_VEGETATION]

    # Pre-scan for FLAIR-2D RGB vegetation/building priors so DALES 3D-only predictions on UAV tree domes
    # are cleanly vetoed by overhead RGB foliage cues without hurting non-green roofs or solar canopies.
    flair_veg_prior = np.zeros(n, dtype=np.float32)
    flair_bldg_prior = np.zeros(n, dtype=np.float32)
    has_flair = False
    for ex in extra_experts:
        if ex.expert_name == "flair_rgb_2d" and ex.class_scores.shape == (n, NUM_EVIDENCE_CHANNELS):
            has_flair = True
            flair_veg_prior[ex.valid_mask] = ex.class_scores[ex.valid_mask, CH_VEGETATION]
            flair_bldg_prior[ex.valid_mask] = ex.class_scores[ex.valid_mask, CH_BUILDING]
    veg_geo_base = veg_expert.class_scores[:, CH_VEGETATION].copy()
    geom = bldg_res.geometry
    exg_all_ev = veg_expert.aux_arrays.get("exg")
    non_green_roof_ok = (exg_all_ev < 0.06) if (isinstance(exg_all_ev, np.ndarray) and exg_all_ev.shape[0] == n) else np.ones(n, dtype=bool)
    true_flat_roof = (
        (
            ((geom.planarity > 0.62) & (geom.normal_consistency > 0.94))
            | ((geom.scattering < 0.045) & (geom.normal_consistency > 0.965) & (geom.planarity > 0.35))
        )
        & non_green_roof_ok
    )

    # Universal V3.0 Modality-Calibrated DALES + 3D Geometry + FLAIR-2D Fusion:
    # - Airborne LiDAR: DALES SPT-2 is IN-DOMAIN primary semantic authority; FLAIR-2D is a tie-breaker
    #   and NEVER vetoes confident DALES buildings (eliminates half-green L-shaped / mossy roofs), while
    #   3D heuristics NEVER override confident DALES vegetation (eliminates red road embankments/hedges).
    # - UAV Photogrammetry: DALES is out-of-domain on curved 2.5D tree domes, so FLAIR-2D + ExG still
    #   veto curved canopy domes while preserving verified planar roofs and masonry walls.
    is_lidar = profile.modality == "airborne_lidar"
    active = ["ground_engine", "building_structure_3d", veg_expert.expert_name]
    expert_bldg_list = [bldg_res.structural_confidence]
    protected_masonry_mask = np.zeros(n, dtype=bool)
    fence_mask_global = np.zeros(n, dtype=bool)
    dales_bldg_global = np.zeros(n, dtype=np.float32)
    dales_veg_global = np.zeros(n, dtype=np.float32)
    has_dales_valid = False
    eps = np.float32(1e-3)
    # Process DALES first (3D semantic boss), then FLAIR-2D RGB so order is deterministic
    ordered_experts = sorted(extra_experts, key=lambda e: 0 if e.expert_name == "dales_spt_3d" else 1)
    for ex in ordered_experts:
        if ex.class_scores.shape != (n, NUM_EVIDENCE_CHANNELS):
            continue
        active.append(ex.expert_name)
        vm = ex.valid_mask
        if not np.any(vm):
            continue

        if ex.expert_name == "dales_spt_3d":
            w_sem = np.float32(0.72 if is_lidar else 0.52)
        elif ex.expert_name == "flair_rgb_2d":
            w_sem = np.float32(0.22 if is_lidar else 0.65)
        else:
            w_sem = np.float32(0.50)
        w_geo = np.float32(1.0 - w_sem)

        p_geo = np.clip(combined[vm], eps, 1.0 - eps)
        p_sem = np.clip(ex.class_scores[vm], eps, 1.0 - eps)

        lo_geo = np.log(p_geo / (1.0 - p_geo))
        lo_sem = np.log(p_sem / (1.0 - p_sem))
        lo_fused = w_geo * lo_geo + w_sem * lo_sem
        p_fused = 1.0 / (1.0 + np.exp(-np.clip(lo_fused, -12.0, 12.0)))

        hag_vm = np.nan_to_num(ground_res.hag[vm], nan=0.0)
        if ex.expert_name == "dales_spt_3d":
            has_dales_valid = True
            dales_bldg_global[vm] = ex.class_scores[vm, CH_BUILDING]
            dales_veg_global[vm] = ex.class_scores[vm, CH_VEGETATION]

            geo_bmask = bldg_res.building_mask[vm]
            b_out = p_fused[:, CH_BUILDING].copy()
            d_bldg = p_sem[:, CH_BUILDING]
            d_veg = p_sem[:, CH_VEGETATION]
            dales_conf_bldg = (d_bldg >= 0.60) & (d_veg < 0.25)
            dales_conf_veg = (d_veg >= 0.65) & (d_bldg < 0.20)

            fv_vm = flair_veg_prior[vm]
            fb_vm = flair_bldg_prior[vm]
            vg_vm = veg_geo_base[vm]
            flat_vm = true_flat_roof[vm]

            # 1) Confirm: 3D Geometry + DALES Building agree, OR in-domain LiDAR confident DALES Building
            confirm_b = (geo_bmask & (d_bldg >= 0.30)) | (is_lidar & dales_conf_bldg & (hag_vm >= 0.40))
            b_out[confirm_b] = np.maximum(b_out[confirm_b], np.maximum(0.88, d_bldg[confirm_b]))

            # Tree veto (ONLY overrides DALES on UAV photogrammetry, NEVER on confident LiDAR DALES buildings!)
            flair_is_tree = has_flair & (fv_vm >= 0.40) & (fb_vm < 0.30)
            rgb_canopy_is_tree = (vg_vm >= 0.40) & (~flat_vm)
            any_tree_veto = (flair_is_tree | rgb_canopy_is_tree) & (~(is_lidar & dales_conf_bldg))

            # 2) Protect crisp 3D planar roofs unless DALES confidently says Vegetation or tree veto fires
            protect_plane = (
                geo_bmask
                & (hag_vm >= 1.5)
                & (d_veg < (0.45 if is_lidar else 0.65))
                & (~dales_conf_veg)
                & (~any_tree_veto)
            )
            b_out[protect_plane] = np.maximum(b_out[protect_plane], np.maximum(0.72, p_geo[protect_plane, CH_BUILDING]))

            # 2b) Protect 3D Facades & Freestanding Compound/Mud Walls + DALES fences (blocked on DALES-confident Veg!)
            comp_vm = bldg_res.component_type[vm]
            is_wall_comp = (comp_vm == COMP_FACADE) | (comp_vm == COMP_BOUNDARY_WALL)
            p_fence_full = ex.aux_arrays.get("p_fence")
            p_fence_vm = p_fence_full[vm] if isinstance(p_fence_full, np.ndarray) and p_fence_full.shape[0] == n else np.zeros_like(hag_vm)
            exg_full = veg_expert.aux_arrays.get("exg")
            exg_vm = exg_full[vm] if isinstance(exg_full, np.ndarray) and exg_full.shape[0] == n else np.zeros_like(hag_vm)
            not_flair_tree = (not has_flair) | (fv_vm < 0.28)
            pt_is_masonry_color = (exg_vm < 0.012) & not_flair_tree
            geom_wall_like = (np.abs(geom.normals[vm, 2]) < 0.65) & (geom.scattering[vm] < 0.30)
            is_roof_or_facade = (comp_vm == COMP_ROOF) | (comp_vm == COMP_FACADE)
            is_boundary_wall = comp_vm == COMP_BOUNDARY_WALL
            is_fence_wall = (
                (~is_roof_or_facade)
                & (hag_vm >= 0.35)
                & (hag_vm <= 4.2)
                & (d_veg < 0.45)
                & (
                    (is_lidar & (p_fence_vm >= 0.45) & (d_bldg < 0.45))
                    | (
                        pt_is_masonry_color
                        & (
                            is_boundary_wall
                            | ((p_fence_vm >= 0.22) & (d_bldg < 0.55))
                            | ((p_fence_vm >= 0.16) & geom_wall_like & (d_bldg < 0.45))
                        )
                    )
                )
            )
            protect_wall = (
                (is_wall_comp & (hag_vm >= 0.35) & pt_is_masonry_color & (~dales_conf_veg) & (d_veg < 0.45))
                | is_fence_wall
                | ((d_bldg >= 0.28) & (hag_vm >= 0.40) & pt_is_masonry_color & geom_wall_like & (d_veg < 0.40))
            )
            b_out[protect_wall] = np.maximum(b_out[protect_wall], 0.80)
            protected_masonry_mask[vm] |= protect_wall
            fence_mask_global[vm] |= is_fence_wall

            # 3) Rescue cluttered/bumpy concrete & mud roofs missed by strict planar PCA
            rescue_clutter = (
                (d_bldg >= 0.45)
                & (hag_vm >= 1.5)
                & (d_veg < 0.35)
                & (is_lidar | ((vg_vm < 0.35) & ((not has_flair) | (fv_vm < 0.32))))
            )
            b_out[rescue_clutter] = np.maximum(b_out[rescue_clutter], np.maximum(0.75, d_bldg[rescue_clutter]))

            # 4) Veto trees (DALES-confident veg ALWAYS wins on LiDAR; FLAIR/canopy vetoes UAV domes)
            veto_tree = (
                ((d_veg >= 0.55) & (d_bldg < 0.25))
                | any_tree_veto
            ) & (~protect_wall) & (~(is_lidar & dales_conf_bldg))
            b_out[veto_tree] *= 0.08
            combined[vm, CH_BUILDING] = np.clip(b_out, 0.0, 1.0)

            # Vegetation fusion: on LiDAR trust DALES veg strongly and suppress on confident DALES buildings
            not_dales_bldg = (d_bldg < 0.35) & (b_out < 0.60) & (~protect_wall)
            v_dales_w = np.float32(0.85 if is_lidar else 0.45)
            v_add = np.clip(
                np.where((hag_vm >= 0.30) & (~protect_wall) & (~(is_lidar & dales_conf_bldg)), v_dales_w * d_veg, 0.0)
                + np.where(not_dales_bldg, p_geo[:, CH_VEGETATION], 0.0),
                0.0,
                1.0,
            )
            v_out = np.maximum(p_fused[:, CH_VEGETATION], v_add)
            v_out[protect_wall] *= 0.15
            if is_lidar:
                v_out[dales_conf_bldg] *= 0.12
            combined[vm, CH_VEGETATION] = np.clip(v_out, 0.0, 1.0)
        else:
            has_dales = "dales_spt_3d" in active
            if has_dales and ex.expert_name == "flair_rgb_2d":
                b_tmp = combined[vm, CH_BUILDING].copy()
                d_b_vm = dales_bldg_global[vm]
                d_v_vm = dales_veg_global[vm]
                lidar_dales_bldg_shield = is_lidar & (d_b_vm >= 0.55) & (d_v_vm < 0.25)
                lidar_dales_veg_shield = is_lidar & (d_v_vm >= 0.65) & (d_b_vm < 0.20)

                # FLAIR strong building reinforces roofs (except where LiDAR DALES confidently says Vegetation)
                strong_sem_bldg = (
                    (p_sem[:, CH_BUILDING] >= 0.55)
                    & (hag_vm >= 1.5)
                    & (p_sem[:, CH_VEGETATION] < 0.25)
                    & (~lidar_dales_veg_shield)
                )
                b_tmp[strong_sem_bldg] = np.maximum(b_tmp[strong_sem_bldg], p_sem[strong_sem_bldg, CH_BUILDING])

                exg_full_f = veg_expert.aux_arrays.get("exg")
                exg_f = exg_full_f[vm] if isinstance(exg_full_f, np.ndarray) and exg_full_f.shape[0] == n else np.zeros_like(hag_vm)
                is_brick_wall = protected_masonry_mask[vm] | (
                    ((bldg_res.component_type[vm] == COMP_FACADE) | (bldg_res.component_type[vm] == COMP_BOUNDARY_WALL))
                    & (exg_f < 0.012)
                    & (p_sem[:, CH_VEGETATION] < 0.28)
                )

                # CRITICAL V3.0 LAW: On Airborne LiDAR, FLAIR-2D NEVER vetoes a DALES-confident Building!
                flair_tree = (
                    ((p_sem[:, CH_VEGETATION] >= 0.36) & (p_sem[:, CH_BUILDING] < 0.30))
                    | ((veg_geo_base[vm] >= 0.46) & (~true_flat_roof[vm]))
                ) & (~(true_flat_roof[vm] & (veg_geo_base[vm] < 0.25))) & (~is_brick_wall) & (~lidar_dales_bldg_shield)
                b_tmp[flair_tree] *= 0.08
                combined[vm, CH_BUILDING] = b_tmp

                w_fveg = np.float32(0.25 if is_lidar else 0.70)
                not_bldg_final = (b_tmp < 0.50) & (~is_brick_wall) & (~lidar_dales_bldg_shield)
                v9_add_veg = np.clip(
                    np.where((hag_vm >= 0.30) & (~is_brick_wall) & (~lidar_dales_bldg_shield), w_fveg * p_sem[:, CH_VEGETATION], 0.0)
                    + np.where(not_bldg_final, veg_geo_base[vm], 0.0),
                    0.0,
                    1.0,
                )
                v_final = np.maximum(combined[vm, CH_VEGETATION] if is_lidar else p_fused[:, CH_VEGETATION], v9_add_veg)
                v_final[is_brick_wall] *= 0.15
                if is_lidar:
                    v_final[lidar_dales_bldg_shield] *= 0.12
                v_final[flair_tree & (hag_vm >= 0.30)] = np.maximum(
                    v_final[flair_tree & (hag_vm >= 0.30)],
                    np.maximum(0.65, p_sem[flair_tree & (hag_vm >= 0.30), CH_VEGETATION]),
                )
                combined[vm, CH_VEGETATION] = np.clip(v_final, 0.0, 1.0)
            else:
                combined[vm, CH_BUILDING] = p_fused[:, CH_BUILDING]
                w_fveg = np.float32(0.35 if profile.modality == "airborne_lidar" else 0.55)
                not_sem_bldg = p_sem[:, CH_BUILDING] < 0.30
                v9_add_veg = np.clip(
                    np.where(hag_vm >= 0.35, w_fveg * p_sem[:, CH_VEGETATION], 0.0)
                    + np.where(not_sem_bldg, p_geo[:, CH_VEGETATION], 0.0),
                    0.0,
                    1.0,
                )
                combined[vm, CH_VEGETATION] = np.maximum(p_fused[:, CH_VEGETATION], v9_add_veg)

                strong_sem_veg = (p_sem[:, CH_VEGETATION] >= 0.55) & (p_sem[:, CH_BUILDING] < 0.25)
                b_tmp = combined[vm, CH_BUILDING]
                b_tmp[strong_sem_veg] *= 0.20
                combined[vm, CH_BUILDING] = b_tmp

                strong_sem_bldg = (p_sem[:, CH_BUILDING] >= 0.62) & (hag_vm >= 1.5) & (p_sem[:, CH_VEGETATION] < 0.25)
                b_tmp2 = combined[vm, CH_BUILDING]
                b_tmp2[strong_sem_bldg] = np.maximum(b_tmp2[strong_sem_bldg], p_sem[strong_sem_bldg, CH_BUILDING])
                combined[vm, CH_BUILDING] = b_tmp2

        expert_bldg_list.append(ex.class_scores[:, CH_BUILDING])

    # Unclassified prior where evidence is weak
    max_known = np.maximum.reduce([combined[:, CH_GROUND], combined[:, CH_VEGETATION], combined[:, CH_BUILDING]])
    combined[:, CH_UNCLASSIFIED] = np.clip(1.0 - max_known, 0.0, 1.0)

    # Disagreement between building & vegetation (or across multiple experts)
    bldg_veg_conflict = np.minimum(combined[:, CH_BUILDING], combined[:, CH_VEGETATION])
    if len(expert_bldg_list) > 1:
        bldg_std = np.std(np.stack(expert_bldg_list, axis=0), axis=0).astype(np.float32)
        disagreement = np.maximum(bldg_veg_conflict, bldg_std)
    else:
        disagreement = bldg_veg_conflict

    boundary = (disagreement >= 0.28) | ((combined[:, CH_BUILDING] >= 0.30) & (combined[:, CH_GROUND] >= 0.30))

    return SharedEvidenceTable(
        combined_scores=combined,
        ground_score=ground_res.ground_score,
        hag=ground_res.hag,
        hag_reliability=ground_res.hag_reliability,
        building_structural_conf=bldg_res.structural_confidence,
        building_id=bldg_res.building_id,
        building_component=bldg_res.component_type,
        veg_evidence_score=combined[:, CH_VEGETATION],
        expert_disagreement=disagreement.astype(np.float32),
        boundary_indicator=boundary,
        modality=profile.modality,
        active_experts=active,
        diagnostics={
            "boundary_point_count": int(np.sum(boundary)),
            "mean_disagreement": round(float(np.mean(disagreement)), 4),
        },
        exg=veg_expert.aux_arrays.get("exg"),
        fence_mask=fence_mask_global,
        flair_veg=flair_veg_prior if has_flair else None,
        dales_bldg=dales_bldg_global if has_dales_valid else None,
        dales_veg=dales_veg_global if has_dales_valid else None,
        flair_bldg=flair_bldg_prior if has_flair else None,
        is_mret=veg_expert.aux_arrays.get("is_mret"),
        multi_return_available=bool(profile.multi_return_available),
    )


def resolve_universal_asprs(
    evidence: SharedEvidenceTable,
    ground_res: GroundEngineResult,
    bldg_res: BuildingStructureResult,
    low_veg_max_m: float = 0.5,
    med_veg_max_m: float = 2.0,
    min_veg_score: float = 0.38,
    min_hag_reliability_for_veg_bands: float = 0.45,
    smooth_xyz: np.ndarray | None = None,
    smooth_k: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce final ASPRS classes (1, 2, 3, 4, 5, 6) and classification source codes.

    Respects HAG reliability: when ground under photogrammetric canopy is extrapolated
    with low reliability (< `min_hag_reliability_for_veg_bands`), avoids confident
    height-band stratification and preserves uncertainty (`ASPRS 1`) unless vegetation
    evidence is overwhelmingly clear (assigned conservatively without false building).
    """
    n = evidence.hag.shape[0]
    cls = np.ones(n, dtype=np.uint8)      # Default ASPRS 1 (Unclassified)
    src = np.zeros(n, dtype=np.uint8)     # 0=abstain, 1=ground, 2=building_struct, 3=veg_reliable_hag, 4=veg_low_hag_rel

    # 1. Verified Ground -> ASPRS 2
    gnd = ground_res.ground_final_mask
    cls[gnd] = 2
    src[gnd] = 1

    # V3.1 3D Edge-Aware Superpoint Graph-Cut (Bilateral Potts MRF) on non-ground probabilities:
    # Snaps noisy interior speckles while cutting sharply at roof-to-tree normal, height & ExG edges!
    veg_s = evidence.veg_evidence_score.copy()
    bldg_s = evidence.combined_scores[:, CH_BUILDING].copy()
    has_neural = any(e not in ("ground_engine", "building_structure_3d", "modality_vegetation_evidence") for e in evidence.active_experts)
    if smooth_xyz is not None and smooth_k >= 3:
        from .graph_cut_refiner import refine_probabilities_graph_cut

        bldg_s, veg_s = refine_probabilities_graph_cut(
            xyz=smooth_xyz,
            normals=bldg_res.geometry.normals,
            non_ground_mask=~gnd,
            bldg_prob=bldg_s,
            veg_prob=veg_s,
            exg=evidence.exg,
            k=max(smooth_k, 10),
            n_iters=4,
            smooth_lambda=0.52,
        )

    # 2. Building Structure + Fused Semantic Building -> ASPRS 6
    hag_clean = np.nan_to_num(evidence.hag, nan=0.0)
    if has_neural:
        bldg = (~gnd) & (
            (bldg_res.building_mask & (bldg_s >= veg_s))
            | ((bldg_s >= 0.60) & (hag_clean >= 1.5) & (bldg_s > veg_s))
            | ((bldg_s >= 0.70) & (hag_clean >= 0.40) & (bldg_s > veg_s + 0.15))
        )
    else:
        bldg = bldg_res.building_mask & (~gnd)
    cls[bldg] = 6
    src[bldg] = 2

    # 2b. Dedicated Fence / Compound & Mud Wall -> ASPRS 20 (LAS 1.2/1.3/1.4 5-bit safe)
    if evidence.fence_mask is not None and evidence.fence_mask.shape[0] == n:
        is_roof_fac = (bldg_res.component_type == COMP_ROOF) | (bldg_res.component_type == COMP_FACADE)
        fence_pts = (~gnd) & (~is_roof_fac) & evidence.fence_mask & (hag_clean >= 0.35) & (hag_clean <= 4.2)
        cls[fence_pts] = 20
        src[fence_pts] = 2
        bldg = bldg | fence_pts

    # 3. Vegetation (ASPRS 3/4/5) on remaining non-ground, non-building points
    rem = (~gnd) & (~bldg)
    hag = evidence.hag
    hag_rel = evidence.hag_reliability

    eff_veg_thresh = np.where(bldg_s < 0.20, min(min_veg_score, 0.32), min_veg_score)
    veg_cand = rem & (veg_s >= eff_veg_thresh) & (veg_s > bldg_s)
    # Reliable HAG -> stratify into Low (3), Medium (4), High (5) Vegetation
    veg_rel_ok = veg_cand & np.isfinite(hag) & (hag >= 0.20) & (hag_rel >= min_hag_reliability_for_veg_bands)
    cls[veg_rel_ok & (hag < low_veg_max_m)] = 3
    cls[veg_rel_ok & (hag >= low_veg_max_m) & (hag < med_veg_max_m)] = 4
    cls[veg_rel_ok & (hag >= med_veg_max_m)] = 5
    src[veg_rel_ok] = 3

    # Low HAG reliability (e.g., center of wide photogrammetric tree crown with no observed ground beneath):
    # Mark source=4 for QA provenance, and when vegetation confidence is clear (>= 0.40) assign
    # ASPRS 3/4/5 so tree crown tops are not left as grey Unclassified holes!
    veg_low_rel = veg_cand & (~veg_rel_ok)
    src[veg_low_rel] = 4
    veg_low_rel_clear = veg_low_rel & (veg_s >= 0.40) & np.isfinite(hag) & (hag >= 0.20)
    cls[veg_low_rel_clear & (hag < low_veg_max_m)] = 3
    cls[veg_low_rel_clear & (hag >= low_veg_max_m) & (hag < med_veg_max_m)] = 4
    cls[veg_low_rel_clear & (hag >= med_veg_max_m)] = 5

    # v5 Post-Resolution Refinement: 1.1m 3D Voxel Majority Snap + Interior Roof Hole Fill (<= 6.4 m^2)
    if smooth_xyz is not None and n >= 32:
        pts_s = np.asarray(smooth_xyz, dtype=np.float64)
        ng_all = ~gnd
        if np.any(ng_all):
            ng_idx = np.flatnonzero(ng_all)
            vx = np.floor(pts_s[ng_idx, 0] / 1.1).astype(np.int64)
            vy = np.floor(pts_s[ng_idx, 1] / 1.1).astype(np.int64)
            vz = np.floor(pts_s[ng_idx, 2] / 1.1).astype(np.int64)
            vx -= vx.min(); vy -= vy.min(); vz -= vz.min()
            sy_v = int(vy.max()) + 2
            sz_v = int(vz.max()) + 2
            vkey = (vx * sy_v + vy) * sz_v + vz
            u_keys, inv, v_cnt = np.unique(vkey, return_inverse=True, return_counts=True)
            cls_ng = cls[ng_idx]
            is_v_ng = ((cls_ng >= 3) & (cls_ng <= 5)).astype(np.int32)
            is_b_ng = (cls_ng == 6).astype(np.int32)
            v_veg_cnt = np.bincount(inv, weights=is_v_ng, minlength=u_keys.size)
            v_bld_cnt = np.bincount(inv, weights=is_b_ng, minlength=u_keys.size)

            unc_ng = cls_ng == 1
            if np.any(unc_ng):
                u_v_tot = v_cnt[inv]
                u_veg_maj = unc_ng & (u_v_tot >= 4) & ((v_veg_cnt[inv] / np.maximum(u_v_tot, 1)) >= 0.55)
                u_bld_maj = unc_ng & (u_v_tot >= 4) & ((v_bld_cnt[inv] / np.maximum(u_v_tot, 1)) >= 0.55)
                if np.any(u_veg_maj):
                    g_idx = ng_idx[u_veg_maj]
                    h_g = np.nan_to_num(hag[g_idx], nan=2.5)
                    cls[g_idx[h_g < low_veg_max_m]] = 3
                    cls[g_idx[(h_g >= low_veg_max_m) & (h_g < med_veg_max_m)]] = 4
                    cls[g_idx[h_g >= med_veg_max_m]] = 5
                if np.any(u_bld_maj):
                    cls[ng_idx[u_bld_maj]] = 6

            # v5 Interior Roof Hole Fill (binary_fill_holes <= 10 cells at 0.8m = 6.4 m^2)
            b_idx = np.flatnonzero((cls == 6) & (hag_clean >= 1.2))
            if b_idx.size >= 25:
                from scipy.ndimage import binary_fill_holes, label as _cc_label
                cell_r = 0.8
                bx0, by0 = float(np.min(pts_s[:, 0])), float(np.min(pts_s[:, 1]))
                bx1, by1 = float(np.max(pts_s[:, 0])), float(np.max(pts_s[:, 1]))
                nx_r = max(3, int(np.ceil((bx1 - bx0) / cell_r)) + 1)
                ny_r = max(3, int(np.ceil((by1 - by0) / cell_r)) + 1)
                if nx_r * ny_r <= 1_000_000:
                    bmask_2d = np.zeros((ny_r, nx_r), dtype=bool)
                    bix = np.clip(((pts_s[b_idx, 0] - bx0) / cell_r).astype(np.int32), 0, nx_r - 1)
                    biy = np.clip(((pts_s[b_idx, 1] - by0) / cell_r).astype(np.int32), 0, ny_r - 1)
                    bmask_2d[biy, bix] = True
                    filled_2d = binary_fill_holes(bmask_2d)
                    holes_2d = filled_2d & (~bmask_2d)
                    if np.any(holes_2d):
                        hlbl, nh = _cc_label(holes_2d)
                        if nh > 0:
                            hsizes = np.bincount(hlbl.ravel())
                            small_h = (hsizes <= 10)
                            small_h[0] = False
                            keep_holes = small_h[hlbl]
                            if np.any(keep_holes):
                                cand_h = np.flatnonzero((cls == 1) & (hag_clean >= 1.2) & (veg_s < 0.45))
                                if cand_h.size > 0:
                                    cix = np.clip(((pts_s[cand_h, 0] - bx0) / cell_r).astype(np.int32), 0, nx_r - 1)
                                    ciy = np.clip(((pts_s[cand_h, 1] - by0) / cell_r).astype(np.int32), 0, ny_r - 1)
                                    cls[cand_h[keep_holes[ciy, cix]]] = 6

    # Stage 5: Object-Level 3D Connected-Component Resolver (eliminates mottled red/grey patches on trees
    # and rescues non-green straight masonry walls touching buildings!)
    if smooth_xyz is not None and n >= 32:
        from scipy.ndimage import binary_dilation, label as _cc_label

        pts_o = np.asarray(smooth_xyz, dtype=np.float64)
        ng_elev = (~gnd) & (hag_clean >= 0.35)
        if np.any(ng_elev):
            idx_e = np.flatnonzero(ng_elev)
            vox_m = 0.65
            ox0, oy0, oz0 = float(np.min(pts_o[idx_e, 0])), float(np.min(pts_o[idx_e, 1])), float(np.min(pts_o[idx_e, 2]))
            vx = np.floor((pts_o[idx_e, 0] - ox0) / vox_m).astype(np.int32)
            vy = np.floor((pts_o[idx_e, 1] - oy0) / vox_m).astype(np.int32)
            vz = np.floor((pts_o[idx_e, 2] - oz0) / vox_m).astype(np.int32)
            nx_v = int(vx.max()) + 1
            ny_v = int(vy.max()) + 1
            nz_v = int(vz.max()) + 1

            # Bound 3D grid size for safety (112m/0.65m = 172 -> ~172x172x40 = 1.1M voxels, ~1MB bool!)
            if nx_v * ny_v * nz_v <= 8_000_000:
                geom_o = bldg_res.geometry
                is_true_plane_e = (geom_o.planarity[idx_e] > 0.60) & (geom_o.normal_consistency[idx_e] > 0.91)
                cls_e = cls[idx_e]

                veg_grid = np.zeros((nx_v, ny_v, nz_v), dtype=bool)
                bldg_grid = np.zeros((nx_v, ny_v, nz_v), dtype=bool)
                unc_grid = np.zeros((nx_v, ny_v, nz_v), dtype=bool)

                m_v = (cls_e >= 3) & (cls_e <= 5)
                m_b = cls_e == 6
                m_u = cls_e == 1
                veg_grid[vx[m_v], vy[m_v], vz[m_v]] = True
                bldg_grid[vx[m_b], vy[m_b], vz[m_b]] = True
                unc_grid[vx[m_u], vy[m_u], vz[m_u]] = True

                # 1) Eradicate false-building red patches embedded in/touching vegetation crowns
                #    Uses CLUSTER-WIDE global normal alignment ||mean(N_top)|| + cluster-wide mean(ExG)
                #    + 3D foliage contact ratio (local 0.5m planarity is blind to 6m curved tree domes!).
                if np.any(bldg_grid) and np.any(veg_grid):
                    veg_dil = binary_dilation(veg_grid, iterations=2)  # ~1.3m 3D neighborhood
                    b_lbl, n_b = _cc_label(bldg_grid)
                    if n_b > 0:
                        pt_b_lbl = b_lbl[vx, vy, vz]
                        b_pts_mask = m_b & (pt_b_lbl > 0)
                        if np.any(b_pts_mask):
                            bl = pt_b_lbl[b_pts_mask]
                            b_idx_global = idx_e[b_pts_mask]
                            b_tot = np.bincount(bl, minlength=n_b + 1).astype(np.float32)
                            b_touch_veg = np.bincount(
                                bl,
                                weights=veg_dil[vx[b_pts_mask], vy[b_pts_mask], vz[b_pts_mask]].astype(np.float32),
                                minlength=n_b + 1,
                            )
                            veg_contact = b_touch_veg / np.maximum(b_tot, 1.0)

                            # Cluster-wide roof-only normal alignment (|n_z| >= 0.55) so vertical building walls
                            # NEVER drag down the alignment of a flat/tilted roof!
                            nrm = geom_o.normals[b_idx_global].copy()
                            flip_n = nrm[:, 2] < 0.0
                            nrm[flip_n] *= -1.0
                            is_top = nrm[:, 2] >= 0.55
                            top_cnt = np.bincount(bl[is_top], minlength=n_b + 1).astype(np.float32)
                            mx_n = np.bincount(bl[is_top], weights=nrm[is_top, 0], minlength=n_b + 1) / np.maximum(top_cnt, 1.0)
                            my_n = np.bincount(bl[is_top], weights=nrm[is_top, 1], minlength=n_b + 1) / np.maximum(top_cnt, 1.0)
                            mz_n = np.bincount(bl[is_top], weights=nrm[is_top, 2], minlength=n_b + 1) / np.maximum(top_cnt, 1.0)
                            roof_norm_align = np.where(top_cnt >= 10, np.sqrt(mx_n * mx_n + my_n * my_n + mz_n * mz_n), 0.95).astype(np.float32)

                            # V2.13 GOAT Building Shield:
                            # Cluster-wide local surface smoothness (scattering, normal_consistency) + bldg_s + veg_s + ExG.
                            # Pitched 2-slope gable roofs have opposing normals so ||mean(N_top)|| drops to ~0.91,
                            # whereas local scattering (~0.002) and normal_consistency (~1.000) stay razor-flat!
                            b_mean_veg = np.bincount(bl, weights=veg_s[b_idx_global], minlength=n_b + 1) / np.maximum(b_tot, 1.0)
                            b_mean_bldg = np.bincount(bl, weights=bldg_s[b_idx_global], minlength=n_b + 1) / np.maximum(b_tot, 1.0)
                            b_mean_scat = np.bincount(bl, weights=geom_o.scattering[b_idx_global], minlength=n_b + 1) / np.maximum(b_tot, 1.0)
                            b_mean_nc = np.bincount(bl, weights=geom_o.normal_consistency[b_idx_global], minlength=n_b + 1) / np.maximum(b_tot, 1.0)
                            if evidence.exg is not None and evidence.exg.shape[0] == n:
                                b_mean_exg = np.bincount(bl, weights=evidence.exg[b_idx_global], minlength=n_b + 1) / np.maximum(b_tot, 1.0)
                            else:
                                b_mean_exg = np.zeros(n_b + 1, dtype=np.float32)

                            flip_comp = np.zeros(n_b + 1, dtype=bool)
                            for cid in range(1, n_b + 1):
                                cnt = b_tot[cid]
                                if cnt < 1:
                                    continue
                                vc = float(veg_contact[cid])
                                rna = float(roof_norm_align[cid])
                                exg_c = float(b_mean_exg[cid])
                                mveg = float(b_mean_veg[cid])
                                mbldg = float(b_mean_bldg[cid])
                                mscat = float(b_mean_scat[cid])
                                mnc = float(b_mean_nc[cid])

                                # ABSOLUTE ROOF-COMPONENT IMMUNITY SHIELD:
                                # Never flip a physically smooth, non-green pitched/flat roof or large confirmed building!
                                is_verified_roof_comp = (
                                    (exg_c < 0.06)
                                    and (mveg < 0.35)
                                    and (
                                        (mscat < 0.065 and mnc >= 0.93)
                                        or (cnt >= 1500 and mbldg >= 0.70 and mscat < 0.11)
                                    )
                                )
                                if is_verified_roof_comp:
                                    continue

                                # Tree-dome flip: requires genuine greenness (ExG >= 0.06) or strong veg score (>= 0.38)
                                # AND non-planar/rough geometry so pitched gable roofs are never mistaken for tree domes.
                                has_veg_evidence = (exg_c >= 0.06) or (mveg >= 0.38)
                                is_rough_or_curved = (mscat >= 0.065) or (mnc < 0.93) or (rna < 0.90)
                                is_tree_patch = (
                                    (vc >= 0.30 and has_veg_evidence and is_rough_or_curved)
                                    or (vc >= 0.55 and cnt < 4000 and (exg_c >= 0.04 or mveg >= 0.32) and is_rough_or_curved)
                                )
                                if is_tree_patch:
                                    flip_comp[cid] = True

                            flip_mask_e = m_b & flip_comp[pt_b_lbl]
                            if np.any(flip_mask_e):
                                g_flip = idx_e[flip_mask_e]
                                h_f = hag_clean[g_flip]
                                cls[g_flip[h_f < low_veg_max_m]] = 3
                                cls[g_flip[(h_f >= low_veg_max_m) & (h_f < med_veg_max_m)]] = 4
                                cls[g_flip[h_f >= med_veg_max_m]] = 5
                                # Update grids for unclassified cleanup below
                                cls_e = cls[idx_e]
                                m_v = (cls_e >= 3) & (cls_e <= 5)
                                m_b = cls_e == 6
                                veg_grid[:] = False
                                bldg_grid[:] = False
                                veg_grid[vx[m_v], vy[m_v], vz[m_v]] = True
                                bldg_grid[vx[m_b], vy[m_b], vz[m_b]] = True

                # 2) Clean up grey (ASPRS 1) holes inside trees -> Veg, or touching buildings -> Building
                if np.any(unc_grid):
                    veg_dil2 = binary_dilation(veg_grid, iterations=2)
                    bldg_dil2 = binary_dilation(bldg_grid, iterations=1)
                    u_lbl, n_u = _cc_label(unc_grid)
                    if n_u > 0:
                        pt_u_lbl = u_lbl[vx, vy, vz]
                        u_pts_mask = m_u & (pt_u_lbl > 0)
                        if np.any(u_pts_mask):
                            ul = pt_u_lbl[u_pts_mask]
                            u_tot = np.bincount(ul, minlength=n_u + 1).astype(np.float32)
                            u_tv = np.bincount(ul, weights=veg_dil2[vx[u_pts_mask], vy[u_pts_mask], vz[u_pts_mask]].astype(np.float32), minlength=n_u + 1) / np.maximum(u_tot, 1.0)
                            u_tb = np.bincount(ul, weights=bldg_dil2[vx[u_pts_mask], vy[u_pts_mask], vz[u_pts_mask]].astype(np.float32), minlength=n_u + 1) / np.maximum(u_tot, 1.0)

                            u_to_veg = (u_tv >= 0.25) & (u_tv > u_tb)
                            u_to_bldg = (u_tb >= 0.35) & (u_tb >= u_tv)
                            u_to_veg[0] = False
                            u_to_bldg[0] = False

                            mv_u = m_u & u_to_veg[pt_u_lbl]
                            if np.any(mv_u):
                                gu = idx_e[mv_u]
                                hu = hag_clean[gu]
                                cls[gu[hu < low_veg_max_m]] = 3
                                cls[gu[(hu >= low_veg_max_m) & (hu < med_veg_max_m)]] = 4
                                cls[gu[hu >= med_veg_max_m]] = 5
                            mb_u = m_u & u_to_bldg[pt_u_lbl]
                            if np.any(mb_u):
                                cls[idx_e[mb_u]] = 6

                # 3) Symmetric Rooftop Green-Speckle Eradication:
                #    Tiny non-green Vegetation (3/4/5) speckles sitting on bumpy roofs, parapets,
                #    or solar-panel edges (touching Building >= 40%, < 1,500 pts, non-green ExG < 0.015)
                #    flip cleanly back to ASPRS 6 (Building) without touching any real tree/bush!
                cls_e = cls[idx_e]
                m_v = (cls_e >= 3) & (cls_e <= 5)
                m_b = cls_e == 6
                if np.any(m_v) and np.any(m_b):
                    veg_grid[:] = False
                    bldg_grid[:] = False
                    veg_grid[vx[m_v], vy[m_v], vz[m_v]] = True
                    bldg_grid[vx[m_b], vy[m_b], vz[m_b]] = True
                    bldg_dil3 = binary_dilation(bldg_grid, iterations=2)
                    v_lbl, n_v = _cc_label(veg_grid)
                    if n_v > 0:
                        pt_v_lbl = v_lbl[vx, vy, vz]
                        v_pts_mask = m_v & (pt_v_lbl > 0)
                        if np.any(v_pts_mask):
                            vl = pt_v_lbl[v_pts_mask]
                            v_idx_global = idx_e[v_pts_mask]
                            v_tot = np.bincount(vl, minlength=n_v + 1).astype(np.float32)
                            v_tb = np.bincount(
                                vl,
                                weights=bldg_dil3[vx[v_pts_mask], vy[v_pts_mask], vz[v_pts_mask]].astype(np.float32),
                                minlength=n_v + 1,
                            ) / np.maximum(v_tot, 1.0)
                            if evidence.exg is not None and evidence.exg.shape[0] == n:
                                v_exg = np.bincount(vl, weights=evidence.exg[v_idx_global], minlength=n_v + 1) / np.maximum(v_tot, 1.0)
                            else:
                                v_exg = np.zeros(n_v + 1, dtype=np.float32)

                            # Flip tiny roof-embedded / parapet-edge speckles to Building (6)
                            speckle_to_bldg = (
                                ((v_tot <= 1500) & (v_tb >= 0.40) & (v_exg < 0.018))
                                | ((v_tot <= 400) & (v_tb >= 0.65))
                            )
                            speckle_to_bldg[0] = False
                            mv_fix = m_v & speckle_to_bldg[pt_v_lbl]
                            if np.any(mv_fix):
                                cls[idx_e[mv_fix]] = 6

                # 3a) V3.0 Object-Level 3D Roof Unification (eliminates half-red / half-green buildings!):
                #     Group elevated smooth roof-like surfaces (HAG >= 1.8m) into 3D connected objects;
                #     if an object is majority Building (or strong DALES Building) and non-foliage,
                #     unify the entire connected roof object to ASPRS 6.
                roof_like_e = (
                    (hag_clean[idx_e] >= 1.8)
                    & (
                        (cls[idx_e] == 6)
                        | ((geom_o.scattering[idx_e] < 0.075) & (geom_o.normal_consistency[idx_e] >= 0.90))
                    )
                )
                if np.any(roof_like_e):
                    rl_grid = np.zeros((nx_v, ny_v, nz_v), dtype=bool)
                    rl_grid[vx[roof_like_e], vy[roof_like_e], vz[roof_like_e]] = True
                    r_lbl, n_r = _cc_label(rl_grid)
                    if n_r > 0:
                        pt_rlbl = r_lbl[vx, vy, vz]
                        rm = roof_like_e & (pt_rlbl > 0)
                        if np.any(rm):
                            rl = pt_rlbl[rm]
                            r_idx_g = idx_e[rm]
                            r_tot = np.bincount(rl, minlength=n_r + 1).astype(np.float32)
                            r_b_cnt = np.bincount(rl, weights=(cls[r_idx_g] == 6).astype(np.float32), minlength=n_r + 1)
                            r_b_frac = r_b_cnt / np.maximum(r_tot, 1.0)
                            r_scat = np.bincount(rl, weights=geom_o.scattering[r_idx_g], minlength=n_r + 1) / np.maximum(r_tot, 1.0)
                            has_db = evidence.dales_bldg is not None and evidence.dales_bldg.shape[0] == n
                            if has_db:
                                r_db = np.bincount(rl, weights=evidence.dales_bldg[r_idx_g], minlength=n_r + 1) / np.maximum(r_tot, 1.0)
                                r_dv = np.bincount(rl, weights=evidence.dales_veg[r_idx_g], minlength=n_r + 1) / np.maximum(r_tot, 1.0)
                            else:
                                r_db = np.zeros(n_r + 1, dtype=np.float32)
                                r_dv = np.zeros(n_r + 1, dtype=np.float32)

                            unify_bldg = (
                                (r_tot >= 80)
                                & (r_scat < 0.070)
                                & (
                                    (has_db & (r_db >= 0.55) & (r_dv < 0.30))
                                    | ((r_b_frac >= 0.52) & (r_dv < 0.35))
                                )
                            )
                            unify_bldg[0] = False
                            u_mask = rm & unify_bldg[pt_rlbl]
                            if np.any(u_mask):
                                g_uni = idx_e[u_mask]
                                # Only unify points that are not clearly dense green foliage overhanging the roof
                                if evidence.exg is not None and evidence.exg.shape[0] == n:
                                    not_overhang_tree = (evidence.exg[g_uni] < 0.12) | (has_db & (evidence.dales_bldg[g_uni] >= 0.50))
                                    g_uni = g_uni[not_overhang_tree]
                                cls[g_uni] = 6

                # 3b) V2.13 Roof-to-Ground Facade & Eave Lock:
                #     Shadowed vertical walls & eaves sitting directly beneath/within 1.0m of a verified
                #     ASPRS 6 roof (HAG >= 2.0m) are locked to Building (6) when strictly non-green and
                #     non-foliage (leaves adjacent green/fluffy trees 100% untouched!).
                ver_roof_mask = (
                    (cls == 6)
                    & (hag_clean >= 2.0)
                    & (np.abs(geom_o.normals[:, 2]) >= 0.55)
                    & (
                        (bldg_res.component_type == COMP_ROOF)
                        | ((geom_o.scattering < 0.045) & (geom_o.normal_consistency >= 0.96))
                        | ((geom_o.planarity > 0.62) & (geom_o.normal_consistency >= 0.94))
                    )
                )
                vr_idx = np.flatnonzero(ver_roof_mask)
                if vr_idx.size >= 40:
                    cell_f = 0.50
                    fx0 = float(np.min(pts_o[vr_idx, 0])) - 2.0
                    fy0 = float(np.min(pts_o[vr_idx, 1])) - 2.0
                    fx1 = float(np.max(pts_o[vr_idx, 0])) + 2.0
                    fy1 = float(np.max(pts_o[vr_idx, 1])) + 2.0
                    nx_f = int(np.floor((fx1 - fx0) / cell_f)) + 3
                    ny_f = int(np.floor((fy1 - fy0) / cell_f)) + 3
                    if nx_f * ny_f <= 2_500_000:
                        rix = np.clip(np.floor((pts_o[vr_idx, 0] - fx0) / cell_f).astype(np.int32), 0, nx_f - 1)
                        riy = np.clip(np.floor((pts_o[vr_idx, 1] - fy0) / cell_f).astype(np.int32), 0, ny_f - 1)
                        roof_occ = np.zeros((ny_f, nx_f), dtype=bool)
                        roof_occ[riy, rix] = True
                        roof_dil = binary_dilation(roof_occ, iterations=2)  # ~1.0m eave/facade margin

                        # Candidate non-ground, non-building, non-fence points under/at roof footprint
                        exg_f_all = evidence.exg
                        fveg_all = evidence.flair_veg
                        fac_cand = (~gnd) & (cls != 6) & (cls != 20) & (hag_clean >= 0.35)
                        if exg_f_all is not None and exg_f_all.shape[0] == n:
                            fac_cand &= (exg_f_all < 0.06)
                        if fveg_all is not None and fveg_all.shape[0] == n:
                            fac_cand &= (fveg_all < 0.35)
                        fac_geom_ok = (
                            ((np.abs(geom_o.normals[:, 2]) < 0.65) & (geom_o.scattering < 0.20))
                            | ((geom_o.scattering < 0.045) & (geom_o.normal_consistency >= 0.95))
                        )
                        fac_cand &= fac_geom_ok & (veg_s < 0.55)
                        fc_idx = np.flatnonzero(fac_cand)
                        if fc_idx.size > 0:
                            fc_x = pts_o[fc_idx, 0]
                            fc_y = pts_o[fc_idx, 1]
                            in_box = (fc_x >= fx0) & (fc_x <= fx1) & (fc_y >= fy0) & (fc_y <= fy1)
                            if np.any(in_box):
                                sub_fc = fc_idx[in_box]
                                cix = np.clip(np.floor((pts_o[sub_fc, 0] - fx0) / cell_f).astype(np.int32), 0, nx_f - 1)
                                ciy = np.clip(np.floor((pts_o[sub_fc, 1] - fy0) / cell_f).astype(np.int32), 0, ny_f - 1)
                                cls[sub_fc[roof_dil[ciy, cix]]] = 6

                # 3c) Universal V3.2 Object-Level Building Verifier (Physical Roof vs. Vegetation Proof):
                #     Uses Interior Penetration (VPI + multi-return), Multi-Plane RANSAC Roof Fit, and
                #     Triple-Agreement Green/FLAIR/Non-Planar override to eliminate false-building hedges
                #     and tree crowns without ever touching real flat, pitched, or green-painted roofs!
                from ..buildings.building_verifier import verify_building_objects

                cls = verify_building_objects(
                    xyz=pts_o,
                    hag=hag_clean,
                    cls=cls,
                    normals=geom_o.normals,
                    scattering=geom_o.scattering,
                    exg=evidence.exg,
                    flair_veg=evidence.flair_veg,
                    flair_bldg=evidence.flair_bldg,
                    is_mret=evidence.is_mret,
                    multi_return_available=evidence.multi_return_available,
                    low_veg_max_m=low_veg_max_m,
                    med_veg_max_m=med_veg_max_m,
                )

                # 4) Universal V2.14 GOAT Fence & Wall Engine -> ASPRS 20 (Fence / Compound & Mud Wall):
                #    Runs across Unclassified (1) + Veg (3/4/5) + open-sky non-roof Building (6) using
                #    local 2.25m 2D XY structure-tensor ribbon detection, Open-Sky-Above roof exclusion,
                #    foliage shielding, and vehicle/pole guards.
                from ..buildings.fence_wall_engine import detect_fences_and_walls

                fw_mask = detect_fences_and_walls(
                    xyz=pts_o,
                    hag=hag_clean,
                    cls=cls,
                    ground_mask=gnd,
                    bldg_res=bldg_res,
                    veg_s=veg_s,
                    exg=evidence.exg,
                    flair_veg=evidence.flair_veg,
                )
                if np.any(fw_mask):
                    cls[fw_mask] = 20
                    src[fw_mask] = 2

    return cls, src
