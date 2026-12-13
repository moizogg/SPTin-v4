"""Module A: Modality Profiler, Feature Contracts, and Branch Router.

Inspects LAS/LAZ metadata, return structure, radiometric/spectral variance,
and geometric sampling characteristics to route point clouds to the
appropriate modality branch (`airborne_lidar`, `uav_photogrammetry`, or
conservative `unknown`), while strictly enforcing model feature contracts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from ..io.las_reader import LASData, LASHeaderInfo, read_las

VALID_MODALITIES = frozenset({"airborne_lidar", "uav_photogrammetry", "unknown"})
BRANCH_FOR_MODALITY = {
    "airborne_lidar": "lidar",
    "uav_photogrammetry": "photogrammetry",
    "unknown": "conservative",
}


@dataclass
class ModalityConfig:
    """Configuration for modality profiling and manual override."""

    mode: str = "auto"  # "auto" | "manual"
    manual_override: str | None = None  # "airborne_lidar" | "uav_photogrammetry" | "unknown"
    sample_size: int = 200_000
    nn_sample_size: int = 10_000
    multi_return_lidar_threshold: float = 0.02  # >=2% genuine multi-return strongly supports LiDAR
    min_channel_std: float = 1e-4

    def validate(self) -> None:
        if self.mode not in ("auto", "manual"):
            raise ValueError(f"modality.mode must be 'auto' or 'manual', got {self.mode!r}")
        if self.manual_override is not None and self.manual_override not in VALID_MODALITIES:
            raise ValueError(
                f"modality.manual_override must be one of {sorted(VALID_MODALITIES)}, "
                f"got {self.manual_override!r}"
            )
        if self.mode == "manual" and self.manual_override is None:
            raise ValueError("modality.mode='manual' requires a non-null manual_override.")


@dataclass
class ModalityProfile:
    """Structured sensor modality and feature availability profile."""

    modality: str
    modality_confidence: float
    manual_override: str | None
    rgb_available: bool
    nir_available: bool
    intensity_available: bool
    multi_return_available: bool
    single_return_percentage: float
    point_count: int
    recommended_processing_branch: str
    profile_warnings: list[str] = field(default_factory=list)
    las_metadata: dict[str, Any] = field(default_factory=dict)
    return_structure: dict[str, Any] = field(default_factory=dict)
    spectral_radiometric: dict[str, Any] = field(default_factory=dict)
    geometric_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=2), encoding="utf-8")
        return p


@dataclass(frozen=True)
class FeatureContract:
    """Declares exact input feature and modality requirements for a model/expert."""

    expert_name: str
    required_features: tuple[str, ...] = ()
    supported_modalities: tuple[str, ...] = ("airborne_lidar", "uav_photogrammetry", "unknown")
    allow_as_auxiliary_out_of_domain: bool = False
    domain_notes: str = ""


@dataclass
class RoutingDecision:
    """Result of evaluating all registered experts against a ModalityProfile."""

    modality: str
    branch: str
    enabled_experts: list[str]
    auxiliary_experts: list[str]
    disabled_experts: dict[str, str]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sample_indices(n: int, max_samples: int) -> np.ndarray:
    if n <= max_samples:
        return np.arange(n, dtype=np.int64)
    step = max(1, n // max_samples)
    idx = np.arange(0, n, step, dtype=np.int64)
    return idx[:max_samples]


def _inspect_channel_variance(arr: np.ndarray | None, min_std: float) -> dict[str, Any]:
    """Check whether a radiometric/spectral channel exists and holds genuine varying data."""
    if arr is None or arr.size == 0:
        return {"present": False, "varying": False, "nonzero_fraction": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr_f = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(arr_f)
    if not np.any(finite):
        return {"present": True, "varying": False, "nonzero_fraction": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    vals = arr_f[finite]
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    vstd = float(np.std(vals))
    nz = float(np.mean(vals > 0.0))
    varying = (vmax > vmin) and (vstd >= min_std) and (nz > 1e-4)
    return {
        "present": True,
        "varying": bool(varying),
        "nonzero_fraction": round(nz, 6),
        "std": round(vstd, 6),
        "min": round(vmin, 4),
        "max": round(vmax, 4),
    }


def _inspect_return_structure(
    return_number: np.ndarray | None,
    number_of_returns: np.ndarray | None,
) -> dict[str, Any]:
    if return_number is None or number_of_returns is None or len(return_number) == 0:
        return {
            "consistent": False,
            "single_return_pct": 0.0,
            "first_return_pct": 0.0,
            "intermediate_return_pct": 0.0,
            "last_return_pct": 0.0,
            "multi_return_pct": 0.0,
            "invalid_return_pct": 100.0,
            "return_number_dist": {},
            "number_of_returns_dist": {},
        }
    rn = np.asarray(return_number, dtype=np.int32)
    nr = np.asarray(number_of_returns, dtype=np.int32)
    n = len(rn)
    valid = (rn >= 1) & (nr >= 1) & (rn <= nr)
    invalid_pct = float(np.mean(~valid)) * 100.0

    only_m = valid & (rn == 1) & (nr == 1)
    first_m = valid & (rn == 1) & (nr > 1)
    inter_m = valid & (rn > 1) & (rn < nr)
    last_m = valid & (rn == nr) & (nr > 1)
    multi_m = valid & (nr > 1)

    rn_u, rn_c = np.unique(rn, return_counts=True)
    nr_u, nr_c = np.unique(nr, return_counts=True)
    return {
        "consistent": bool(invalid_pct < 5.0 and np.any(valid)),
        "single_return_pct": round(float(np.mean(only_m)) * 100.0, 4),
        "first_return_pct": round(float(np.mean(first_m)) * 100.0, 4),
        "intermediate_return_pct": round(float(np.mean(inter_m)) * 100.0, 4),
        "last_return_pct": round(float(np.mean(last_m)) * 100.0, 4),
        "multi_return_pct": round(float(np.mean(multi_m)) * 100.0, 4),
        "invalid_return_pct": round(invalid_pct, 4),
        "return_number_dist": {str(int(k)): int(v) for k, v in zip(rn_u[:16], rn_c[:16])},
        "number_of_returns_dist": {str(int(k)): int(v) for k, v in zip(nr_u[:16], nr_c[:16])},
    }


def _inspect_geometry(xyz: np.ndarray, total_points: int, nn_sample_size: int) -> dict[str, Any]:
    if xyz.shape[0] < 4:
        return {
            "point_density_pts_m2": 0.0,
            "nn_spacing_median_m": 0.0,
            "nn_spacing_p90_m": 0.0,
            "density_cv": 0.0,
            "z_min": 0.0,
            "z_max": 0.0,
            "z_std": 0.0,
        }
    xy = xyz[:, :2]
    z = xyz[:, 2]
    dx = max(1e-3, float(np.ptp(xy[:, 0])))
    dy = max(1e-3, float(np.ptp(xy[:, 1])))
    area = dx * dy
    density = float(total_points) / area

    # Nearest-neighbor spacing on a spatially distributed subsample
    m = min(xyz.shape[0], nn_sample_size)
    sub_idx = _sample_indices(xyz.shape[0], m)
    tree = cKDTree(xy[sub_idx])
    dists, _ = tree.query(xy[sub_idx], k=2)
    nn = dists[:, 1]
    nn_valid = nn[np.isfinite(nn) & (nn > 0.0)]
    nn_med = float(np.median(nn_valid)) if nn_valid.size > 0 else 0.0
    nn_p90 = float(np.percentile(nn_valid, 90)) if nn_valid.size > 0 else 0.0

    # Local 2D grid density variation (coefficient of variation across occupied cells)
    cell = max(1.0, min(10.0, np.sqrt(area / 400.0)))
    ix = np.floor((xy[:, 0] - np.min(xy[:, 0])) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - np.min(xy[:, 1])) / cell).astype(np.int64)
    keys = ix * (int(np.max(iy)) + 2) + iy
    _, counts = np.unique(keys, return_counts=True)
    density_cv = float(np.std(counts) / max(1e-6, np.mean(counts))) if counts.size > 1 else 0.0

    return {
        "bbox_extent_m": [round(dx, 2), round(dy, 2), round(float(np.ptp(z)), 2)],
        "point_density_pts_m2": round(density, 4),
        "nn_spacing_median_m": round(nn_med, 4),
        "nn_spacing_p90_m": round(nn_p90, 4),
        "density_cv": round(density_cv, 4),
        "z_min": round(float(np.min(z)), 3),
        "z_max": round(float(np.max(z)), 3),
        "z_std": round(float(np.std(z)), 3),
    }


def _infer_modality(
    header: LASHeaderInfo | None,
    ret_info: dict[str, Any],
    rgb_info: dict[str, Any],
    nir_info: dict[str, Any],
    int_info: dict[str, Any],
    scan_angle_info: dict[str, Any],
    geom_info: dict[str, Any],
    cfg: ModalityConfig,
) -> tuple[str, float, list[str]]:
    """Combine multi-cue evidence conservatively without single-attribute shortcuts."""
    warnings: list[str] = []
    lidar_score = 0.0
    photo_score = 0.0

    multi_ret_frac = ret_info["multi_return_pct"] / 100.0
    has_multi_ret = ret_info["consistent"] and (multi_ret_frac >= cfg.multi_return_lidar_threshold)
    has_rgb = bool(rgb_info["varying"])
    has_nir = bool(nir_info["varying"])
    has_intensity = bool(int_info["varying"])
    has_scan_angle = bool(scan_angle_info["varying"])

    if not ret_info["consistent"]:
        warnings.append(
            f"Return fields inconsistent ({ret_info['invalid_return_pct']:.1f}% invalid); "
            "return metadata excluded from modality inference."
        )
    if rgb_info["present"] and not has_rgb:
        warnings.append("RGB fields exist in header but contain constant/placeholder values.")
    if int_info["present"] and not has_intensity:
        warnings.append("Intensity field exists but contains constant/placeholder values.")
    if nir_info["present"] and not has_nir:
        warnings.append("NIR field exists but contains constant/placeholder values.")

    # Evidence scoring (no single attribute alone decides photogrammetry!)
    if has_multi_ret:
        lidar_score += 0.55
    if has_intensity:
        lidar_score += 0.25
    if has_scan_angle:
        lidar_score += 0.20
    if has_nir:
        lidar_score += 0.15

    # Photogrammetry requires MULTIPLE corroborating cues:
    # RGB genuinely varying + NO multi-return + NO genuine intensity + NO scan angle variation
    if has_rgb and (not has_multi_ret) and (not has_intensity) and (not has_scan_angle):
        photo_score += 0.70
        if geom_info.get("point_density_pts_m2", 0.0) >= 15.0:
            photo_score += 0.15
        if header is not None and any(
            kw in (header.generating_software + " " + header.system_identifier).lower()
            for kw in ("pix4d", "metashape", "agisoft", "dji terra", "opendronemap", "realitycapture", "photogram")
        ):
            photo_score += 0.15
    elif has_rgb and (not has_multi_ret) and (not has_intensity):
        # Single-return RGB without intensity, but scan_angle present -> moderate photo cue
        photo_score += 0.45

    if header is not None and any(
        kw in (header.generating_software + " " + header.system_identifier).lower()
        for kw in ("riegl", "leica", "optect", "optex", "velodyne", "ouster", "livox", "lidar", "lastools")
    ):
        lidar_score += 0.15

    lidar_score = min(1.0, lidar_score)
    photo_score = min(1.0, photo_score)

    # Conservative decision rule: require clear separation and minimum confidence
    if lidar_score >= 0.55 and (lidar_score - photo_score) >= 0.25:
        return "airborne_lidar", round(lidar_score, 4), warnings
    if photo_score >= 0.65 and (photo_score - lidar_score) >= 0.25:
        return "uav_photogrammetry", round(photo_score, 4), warnings

    warnings.append(
        f"Ambiguous sensor evidence (lidar_score={lidar_score:.2f}, photo_score={photo_score:.2f}); "
        "falling back to 'unknown' conservative branch."
    )
    return "unknown", round(max(lidar_score, photo_score) * 0.5, 4), warnings


def profile_las_data(
    las: LASData,
    config: ModalityConfig | None = None,
) -> ModalityProfile:
    """Profile an already-loaded LASData object using bounded strided sampling."""
    cfg = config or ModalityConfig()
    cfg.validate()

    n = int(len(las.X))
    idx = _sample_indices(n, cfg.sample_size)
    xyz_sample = las.xyz[idx]

    ret_info = _inspect_return_structure(
        las.return_number[idx] if las.return_number is not None else None,
        las.number_of_returns[idx] if las.number_of_returns is not None else None,
    )
    rgb_sample = (
        np.column_stack([las.red[idx], las.green[idx], las.blue[idx]])
        if (las.red is not None and las.green is not None and las.blue is not None)
        else None
    )
    rgb_info = _inspect_channel_variance(rgb_sample, cfg.min_channel_std)
    nir_sample = las.nir[idx] if las.nir is not None else None
    nir_info = _inspect_channel_variance(nir_sample, cfg.min_channel_std)
    int_sample = las.intensity[idx] if las.intensity is not None else None
    int_info = _inspect_channel_variance(int_sample, cfg.min_channel_std)

    sa_arr = las.scan_angle if las.scan_angle is not None else las.scan_angle_rank
    sa_sample = sa_arr[idx] if sa_arr is not None else None
    sa_info = _inspect_channel_variance(sa_sample, cfg.min_channel_std)

    geom_info = _inspect_geometry(xyz_sample, total_points=n, nn_sample_size=cfg.nn_sample_size)

    inferred_mod, conf, warnings = _infer_modality(
        las.header, ret_info, rgb_info, nir_info, int_info, sa_info, geom_info, cfg
    )

    if cfg.mode == "manual" and cfg.manual_override is not None:
        final_mod = cfg.manual_override
        if final_mod != inferred_mod:
            warnings.append(
                f"Manual modality override '{final_mod}' applied (auto-inferred '{inferred_mod}' conf={conf:.2f})."
            )
        final_conf = 1.0
        override_val = final_mod
    else:
        final_mod = inferred_mod
        final_conf = conf
        override_val = None

    hdr = las.header
    las_meta = {
        "las_version": hdr.version_str,
        "point_format": hdr.point_format_id,
        "point_count": n,
        "scales": list(hdr.scales),
        "offsets": list(hdr.offsets),
        "crs_wkt": hdr.crs_wkt,
        "system_identifier": hdr.system_identifier,
        "generating_software": hdr.generating_software,
        "has_gps_time": hdr.has_gps_time,
        "extra_byte_dims": list(hdr.extra_byte_dims.keys()),
    }

    multi_ret_avail = bool(
        ret_info["consistent"] and (ret_info["multi_return_pct"] / 100.0 >= cfg.multi_return_lidar_threshold)
    )

    return ModalityProfile(
        modality=final_mod,
        modality_confidence=final_conf,
        manual_override=override_val,
        rgb_available=bool(rgb_info["varying"]),
        nir_available=bool(nir_info["varying"]),
        intensity_available=bool(int_info["varying"]),
        multi_return_available=multi_ret_avail,
        single_return_percentage=float(ret_info["single_return_pct"]),
        point_count=n,
        recommended_processing_branch=BRANCH_FOR_MODALITY[final_mod],
        profile_warnings=warnings,
        las_metadata=las_meta,
        return_structure=ret_info,
        spectral_radiometric={
            "rgb": rgb_info,
            "nir": nir_info,
            "intensity": int_info,
            "scan_angle": sa_info,
        },
        geometric_evidence=geom_info,
    )


def profile_las_file(
    path: str | Path,
    config: ModalityConfig | None = None,
) -> ModalityProfile:
    """Profile a LAS/LAZ file on disk."""
    las = read_las(path)
    return profile_las_data(las, config=config)


class ModalityRouter:
    """Routes experts based on ModalityProfile and explicit FeatureContracts."""

    def __init__(self, contracts: Sequence[FeatureContract]) -> None:
        self.contracts: list[FeatureContract] = list(contracts)

    def _feature_map(self, profile: ModalityProfile) -> dict[str, bool]:
        return {
            "xyz": profile.point_count > 0,
            "rgb": profile.rgb_available,
            "nir": profile.nir_available,
            "intensity": profile.intensity_available,
            "multi_return": profile.multi_return_available,
            "hag": True,  # Computed by GroundEngine with explicit reliability
        }

    def route(self, profile: ModalityProfile) -> RoutingDecision:
        avail = self._feature_map(profile)
        enabled: list[str] = []
        auxiliary: list[str] = []
        disabled: dict[str, str] = {}
        warnings: list[str] = list(profile.profile_warnings)

        for c in self.contracts:
            missing = [f for f in c.required_features if not avail.get(f, False)]
            if missing:
                disabled[c.expert_name] = (
                    f"Missing required verified feature(s): {', '.join(missing)} "
                    "(never fabricated)."
                )
                continue

            if profile.modality not in c.supported_modalities:
                if c.allow_as_auxiliary_out_of_domain:
                    auxiliary.append(c.expert_name)
                    warnings.append(
                        f"Expert '{c.expert_name}' running as low-weight auxiliary out-of-domain "
                        f"on '{profile.modality}' ({c.domain_notes or 'domain shift documented'})."
                    )
                else:
                    disabled[c.expert_name] = (
                        f"Modality '{profile.modality}' not in supported_modalities "
                        f"{list(c.supported_modalities)}."
                    )
                continue

            enabled.append(c.expert_name)

        return RoutingDecision(
            modality=profile.modality,
            branch=profile.recommended_processing_branch,
            enabled_experts=enabled,
            auxiliary_experts=auxiliary,
            disabled_experts=disabled,
            warnings=warnings,
        )
