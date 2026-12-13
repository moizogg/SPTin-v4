"""Stage E: Multi-cue superpoint/voxel vegetation evidence (SPTinVisualizer v8.5).

Computes auxiliary structural, height-roughness, guarded multi-return, and
visible-spectrum RGB vegetation evidence aggregated at the superpoint level.

Scientific honesty & design guarantees:
- Visible RGB indices (ExG, GRVI, GLI, VARI, HSV saturation/value, RGB
  chromaticity) are strictly auxiliary visible-spectrum cues and are NEVER
  equated to near-infrared NDVI.
- RGB is never used as a hard rule that pushes dry, shadowed, or autumn trees
  into Building; structural scattering/roughness cues carry primary weight.
- Multi-return ratio is auto-guarded: if LAS return metadata is missing or
  invalid (e.g., return_number == 0 or number_of_returns == 0, as audited in
  `cables PCD las.las`), multi-return weight is cleanly zeroed without error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np


@dataclass
class VegetationEvidenceResult:
    """Superpoint-level auxiliary vegetation cues and soft evidence score."""

    n_superpoints: int
    veg_evidence_score: np.ndarray        # (S,) float32 in [0, 1]
    z_roughness: np.ndarray               # (S,) float32 (meters)
    chm_variance: np.ndarray              # (S,) float32 (meters^2)
    pca_linearity: np.ndarray             # (S,) float32 in [0, 1]
    pca_planarity: np.ndarray             # (S,) float32 in [0, 1]
    pca_scattering: np.ndarray            # (S,) float32 in [0, 1]
    multi_return_ratio: np.ndarray        # (S,) float32 in [0, 1]
    exg: np.ndarray                       # (S,) float32
    grvi: np.ndarray                      # (S,) float32
    gli: np.ndarray                       # (S,) float32
    vari: np.ndarray                      # (S,) float32
    hsv_saturation: np.ndarray            # (S,) float32 in [0, 1]
    hsv_value: np.ndarray                 # (S,) float32 in [0, 1]
    rgb_green_chromaticity: np.ndarray    # (S,) float32 in [0, 1]
    rgb_valid: bool
    multi_return_valid: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_VEG_CONFIG: dict[str, Any] = {
    "min_valid_return_fraction": 0.01,
    "min_rgb_std": 1e-4,
    "roughness_scale_m": 0.65,
    "chm_var_scale_m2": 0.50,
    "weight_scattering": 0.34,
    "weight_roughness": 0.24,
    "weight_chm_var": 0.16,
    "weight_multi_return": 0.12,
    "weight_rgb_visible": 0.14,
    "planarity_penalty_weight": 0.22,
    "linearity_penalty_weight": 0.18,
}


def normalize_rgb(rgb: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], bool, str]:
    """Normalize an (N, 3) RGB array consistently into float32 [0, 1].

    Handles 16-bit LAS RGB (0..65535), 8-bit RGB (0..255), and already-scaled
    float [0, 1] RGB. Returns `(rgb_norm, is_valid, scale_mode)`.
    """
    if rgb is None:
        return None, False, "missing"
    arr = np.asarray(rgb)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        return None, False, "invalid_shape"

    arr_f = arr.astype(np.float32, copy=False)
    finite_mask = np.isfinite(arr_f)
    if not np.any(finite_mask):
        return None, False, "non_finite"

    max_val = float(np.nanmax(arr_f))
    min_val = float(np.nanmin(arr_f))
    if max_val <= 0.0 or (max_val - min_val) < 1e-6:
        return None, False, "constant_zero_or_flat"

    if max_val > 255.0:
        scale = 65535.0
        mode = "uint16_div_65535"
    elif max_val > 1.0:
        scale = 255.0
        mode = "uint8_div_255"
    else:
        scale = 1.0
        mode = "float_0_1"

    norm = np.clip(arr_f / scale, 0.0, 1.0).astype(np.float32, copy=False)
    if float(np.std(norm)) < DEFAULT_VEG_CONFIG["min_rgb_std"]:
        return norm, False, f"{mode}_low_variance"
    return norm, True, mode


def compute_visible_rgb_indices(rgb_norm: np.ndarray) -> dict[str, np.ndarray]:
    """Compute visible-spectrum RGB vegetation indices & HSV stats on float32 [0, 1].

    Note: These are strictly visible-spectrum cues (NOT NIR NDVI).
    """
    r = rgb_norm[:, 0].astype(np.float32, copy=False)
    g = rgb_norm[:, 1].astype(np.float32, copy=False)
    b = rgb_norm[:, 2].astype(np.float32, copy=False)
    eps = np.float32(1e-6)

    rgb_sum = r + g + b + eps
    rn = r / rgb_sum
    gn = g / rgb_sum
    bn = b / rgb_sum

    exg = (2.0 * gn - rn - bn).astype(np.float32)
    grvi = ((g - r) / (g + r + eps)).astype(np.float32)
    gli = ((2.0 * g - r - b) / (2.0 * g + r + b + eps)).astype(np.float32)
    vari = np.clip((g - r) / (g + r - b + eps), -1.0, 1.0).astype(np.float32)

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    hsv_v = cmax.astype(np.float32)
    hsv_s = np.where(cmax > eps, delta / (cmax + eps), 0.0).astype(np.float32)

    return {
        "exg": exg,
        "grvi": grvi,
        "gli": gli,
        "vari": vari,
        "hsv_saturation": hsv_s,
        "hsv_value": hsv_v,
        "green_chromaticity": gn.astype(np.float32),
    }


def _compute_superpoint_pca(
    xyz: np.ndarray,
    sp_ids: np.ndarray,
    n_sp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized chunk-safe per-superpoint covariance & PCA eigen-features.

    Returns `(linearity, planarity, scattering, z_roughness)` of shape `(n_sp,)`.
    Uses second-moment accumulation via `np.bincount` — O(N) time and O(S) RAM,
    never building point-by-point loops over millions of points.
    """
    counts = np.bincount(sp_ids, minlength=n_sp).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)

    # Shift coordinates by global min for numerical precision in float64
    origin = np.min(xyz, axis=0).astype(np.float64)
    x = xyz[:, 0].astype(np.float64) - origin[0]
    y = xyz[:, 1].astype(np.float64) - origin[1]
    z = xyz[:, 2].astype(np.float64) - origin[2]

    mx = np.bincount(sp_ids, weights=x, minlength=n_sp) / safe_counts
    my = np.bincount(sp_ids, weights=y, minlength=n_sp) / safe_counts
    mz = np.bincount(sp_ids, weights=z, minlength=n_sp) / safe_counts

    dx = x - mx[sp_ids]
    dy = y - my[sp_ids]
    dz = z - mz[sp_ids]

    cxx = np.bincount(sp_ids, weights=dx * dx, minlength=n_sp) / safe_counts
    cxy = np.bincount(sp_ids, weights=dx * dy, minlength=n_sp) / safe_counts
    cxz = np.bincount(sp_ids, weights=dx * dz, minlength=n_sp) / safe_counts
    cyy = np.bincount(sp_ids, weights=dy * dy, minlength=n_sp) / safe_counts
    cyz = np.bincount(sp_ids, weights=dy * dz, minlength=n_sp) / safe_counts
    czz = np.bincount(sp_ids, weights=dz * dz, minlength=n_sp) / safe_counts

    z_roughness = np.sqrt(np.maximum(czz, 0.0)).astype(np.float32)

    cov = np.empty((n_sp, 3, 3), dtype=np.float64)
    cov[:, 0, 0] = cxx
    cov[:, 0, 1] = cxy
    cov[:, 0, 2] = cxz
    cov[:, 1, 0] = cxy
    cov[:, 1, 1] = cyy
    cov[:, 1, 2] = cyz
    cov[:, 2, 0] = cxz
    cov[:, 2, 1] = cyz
    cov[:, 2, 2] = czz

    # Symmetric eigenvalues in ascending order -> reverse to l1 >= l2 >= l3
    evals = np.linalg.eigvalsh(cov)
    evals = np.maximum(evals, 0.0)
    l3 = evals[:, 0]
    l2 = evals[:, 1]
    l1 = evals[:, 2]

    valid = (counts >= 3.0) & (l1 > 1e-9)
    denom = np.where(valid, l1, 1.0)
    linearity = np.where(valid, (l1 - l2) / denom, 0.0).astype(np.float32)
    planarity = np.where(valid, (l2 - l3) / denom, 0.0).astype(np.float32)
    scattering = np.where(valid, l3 / denom, 0.0).astype(np.float32)

    return linearity, planarity, scattering, z_roughness


def compute_superpoint_vegetation_evidence(
    xyz: np.ndarray,
    superpoint_ids: np.ndarray,
    n_superpoints: int,
    hag: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    return_number: Optional[np.ndarray] = None,
    number_of_returns: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> VegetationEvidenceResult:
    """Compute Stage E superpoint-level vegetation evidence in O(N) time / O(S) RAM.

    Args:
        xyz: (N, 3) point coordinates.
        superpoint_ids: (N,) int32 superpoint indices in `[0, n_superpoints - 1]`.
        n_superpoints: Total number of superpoints `S`.
        hag: Optional (N,) Height Above Ground array (NaN allowed).
        rgb: Optional (N, 3) RGB array (uint8, uint16, or float [0, 1]).
        return_number: Optional (N,) LAS return_number array.
        number_of_returns: Optional (N,) LAS number_of_returns array.
        config: Optional dict overriding `DEFAULT_VEG_CONFIG`.

    Returns:
        `VegetationEvidenceResult` with per-superpoint features and soft score.
    """
    cfg = dict(DEFAULT_VEG_CONFIG)
    if config:
        cfg.update(config)

    n_sp = int(n_superpoints)
    sp_ids = np.asarray(superpoint_ids, dtype=np.int32)
    n_pts = int(xyz.shape[0])

    if n_pts == 0 or n_sp == 0:
        empty = np.zeros(n_sp, dtype=np.float32)
        return VegetationEvidenceResult(
            n_superpoints=n_sp,
            veg_evidence_score=empty.copy(),
            z_roughness=empty.copy(),
            chm_variance=empty.copy(),
            pca_linearity=empty.copy(),
            pca_planarity=empty.copy(),
            pca_scattering=empty.copy(),
            multi_return_ratio=empty.copy(),
            exg=empty.copy(),
            grvi=empty.copy(),
            gli=empty.copy(),
            vari=empty.copy(),
            hsv_saturation=empty.copy(),
            hsv_value=empty.copy(),
            rgb_green_chromaticity=empty.copy(),
            rgb_valid=False,
            multi_return_valid=False,
            diagnostics={"empty": True},
        )

    counts = np.bincount(sp_ids, minlength=n_sp).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)

    # 1. Geometric PCA + Z roughness
    linearity, planarity, scattering, z_roughness = _compute_superpoint_pca(
        xyz, sp_ids, n_sp
    )

    # 2. Canopy-height variance (HAG variance over valid HAG)
    chm_variance = np.zeros(n_sp, dtype=np.float32)
    if hag is not None:
        hag_arr = np.asarray(hag, dtype=np.float64)
        valid_h = np.isfinite(hag_arr)
        if np.any(valid_h):
            sp_h = sp_ids[valid_h]
            hv = hag_arr[valid_h]
            h_cnt = np.bincount(sp_h, minlength=n_sp).astype(np.float64)
            h_safe = np.maximum(h_cnt, 1.0)
            h_mean = np.bincount(sp_h, weights=hv, minlength=n_sp) / h_safe
            dh = hv - h_mean[sp_h]
            h_var = np.bincount(sp_h, weights=dh * dh, minlength=n_sp) / h_safe
            chm_variance = np.where(h_cnt >= 2.0, np.maximum(h_var, 0.0), 0.0).astype(
                np.float32
            )

    # 3. Guarded multi-return ratio (auto-disabled if returns are invalid/zero)
    multi_return_ratio = np.zeros(n_sp, dtype=np.float32)
    multi_return_valid = False
    valid_return_frac = 0.0
    if return_number is not None and number_of_returns is not None:
        rn = np.asarray(return_number)
        nr = np.asarray(number_of_returns)
        valid_ret = (rn >= 1) & (nr >= 1) & (rn <= nr)
        valid_return_frac = float(np.mean(valid_ret))
        if valid_return_frac >= float(cfg["min_valid_return_fraction"]):
            multi_return_valid = True
            is_multi = (valid_ret & (nr > 1)).astype(np.float64)
            v_cnt = np.bincount(sp_ids, weights=valid_ret.astype(np.float64), minlength=n_sp)
            m_cnt = np.bincount(sp_ids, weights=is_multi, minlength=n_sp)
            multi_return_ratio = np.where(
                v_cnt > 0.0, m_cnt / np.maximum(v_cnt, 1.0), 0.0
            ).astype(np.float32)

    # 4. Visible-spectrum RGB indices (aggregated per superpoint first -> low RAM!)
    rgb_norm, rgb_valid, rgb_mode = normalize_rgb(rgb)
    exg = np.zeros(n_sp, dtype=np.float32)
    grvi = np.zeros(n_sp, dtype=np.float32)
    gli = np.zeros(n_sp, dtype=np.float32)
    vari = np.zeros(n_sp, dtype=np.float32)
    hsv_s = np.zeros(n_sp, dtype=np.float32)
    hsv_v = np.zeros(n_sp, dtype=np.float32)
    gn = np.zeros(n_sp, dtype=np.float32)

    if rgb_valid and rgb_norm is not None:
        sp_rgb = np.empty((n_sp, 3), dtype=np.float32)
        for ch in range(3):
            sp_rgb[:, ch] = (
                np.bincount(sp_ids, weights=rgb_norm[:, ch].astype(np.float64), minlength=n_sp)
                / safe_counts
            ).astype(np.float32)
        vis = compute_visible_rgb_indices(sp_rgb)
        exg = vis["exg"]
        grvi = vis["grvi"]
        gli = vis["gli"]
        vari = vis["vari"]
        hsv_s = vis["hsv_saturation"]
        hsv_v = vis["hsv_value"]
        gn = vis["green_chromaticity"]

    # 5. Soft multi-cue vegetation score (NO hard greenness cutoff!)
    # Structural scattering + Z-roughness + CHM variance work even for dry/shadowed trees.
    s_scat = np.clip(scattering / 0.30, 0.0, 1.0)
    s_rough = np.clip(z_roughness / float(cfg["roughness_scale_m"]), 0.0, 1.0)
    s_chm = np.clip(chm_variance / float(cfg["chm_var_scale_m2"]), 0.0, 1.0)
    s_mr = np.clip(multi_return_ratio / 0.35, 0.0, 1.0) if multi_return_valid else np.zeros(n_sp, dtype=np.float32)

    if rgb_valid:
        # Soft visible greenness boost: positive when visibly green, neutral (0.35) when dry/brown
        # so dry foliage is never penalized into Building.
        raw_green = (
            0.40 * np.clip((exg + 0.02) / 0.25, 0.0, 1.0)
            + 0.30 * np.clip((grvi + 0.05) / 0.30, 0.0, 1.0)
            + 0.30 * np.clip((gli + 0.02) / 0.25, 0.0, 1.0)
        )
        # Attenuate greenness slightly if HSV value is very dark (deep shadow)
        shadow_weight = np.clip(hsv_v / 0.15, 0.25, 1.0)
        s_rgb = np.maximum(0.35, raw_green * shadow_weight + 0.35 * (1.0 - shadow_weight))
    else:
        s_rgb = np.zeros(n_sp, dtype=np.float32)

    w_scat = float(cfg["weight_scattering"])
    w_rough = float(cfg["weight_roughness"])
    w_chm = float(cfg["weight_chm_var"])
    w_mr = float(cfg["weight_multi_return"]) if multi_return_valid else 0.0
    w_rgb = float(cfg["weight_rgb_visible"]) if rgb_valid else 0.0
    w_total = max(w_scat + w_rough + w_chm + w_mr + w_rgb, 1e-6)

    raw_score = (
        w_scat * s_scat
        + w_rough * s_rough
        + w_chm * s_chm
        + w_mr * s_mr
        + w_rgb * s_rgb
    ) / w_total

    # Soft penalties for strongly planar roofs/walls or strongly linear wires/poles
    # (never a hard override; bounded so dense foliage still dominates)
    planar_pen = float(cfg["planarity_penalty_weight"]) * np.clip((planarity - 0.65) / 0.35, 0.0, 1.0)
    linear_pen = float(cfg["linearity_penalty_weight"]) * np.clip((linearity - 0.72) / 0.28, 0.0, 1.0)
    veg_score = np.clip(raw_score - planar_pen - linear_pen, 0.0, 1.0).astype(np.float32)

    return VegetationEvidenceResult(
        n_superpoints=n_sp,
        veg_evidence_score=veg_score,
        z_roughness=z_roughness,
        chm_variance=chm_variance,
        pca_linearity=linearity,
        pca_planarity=planarity,
        pca_scattering=scattering,
        multi_return_ratio=multi_return_ratio,
        exg=exg,
        grvi=grvi,
        gli=gli,
        vari=vari,
        hsv_saturation=hsv_s,
        hsv_value=hsv_v,
        rgb_green_chromaticity=gn,
        rgb_valid=rgb_valid,
        multi_return_valid=multi_return_valid,
        diagnostics={
            "rgb_scale_mode": rgb_mode,
            "rgb_valid": rgb_valid,
            "multi_return_valid": multi_return_valid,
            "valid_return_fraction": valid_return_frac,
            "visible_rgb_note": "Auxiliary visible-spectrum cues only; NOT NIR NDVI.",
            "mean_veg_score": float(np.mean(veg_score)),
        },
    )
