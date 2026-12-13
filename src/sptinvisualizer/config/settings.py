"""YAML configuration loaders and dataclass validation for SPTinVisualizer v8."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .classes import ALLOWED_ASPRS_CODES

VALID_EXPORT_PROFILES = frozenset({"profile_a_extended_1_4", "profile_b_legacy"})


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return a top-level mapping."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {cfg_path}")
    return data


@dataclass
class InputProfileConfig:
    expected_filename: str = "Sample PCD las.las"
    read_only: bool = True
    expected_point_count: int = 579034
    expected_density_pts_per_m2: float = 10.28
    expected_median_nn_dist_m: float = 0.197
    coordinate_units: str = "metres"
    nir_available: bool = False
    rgb_bit_depth: int = 16
    expected_intensity_p99: float = 20303.0

    def __post_init__(self) -> None:
        if not self.read_only:
            raise ValueError("Revision 3.1 requires input LAS to remain strictly read_only=True.")
        if self.expected_point_count <= 0:
            raise ValueError("expected_point_count must be positive.")


@dataclass
class OutputConfig:
    output_dir: str = "artifacts"
    las_filename: str = "Sample_PCD_las_V8_Production.las"
    laz_filename: str = "Sample_PCD_las_V8_Production.laz"
    write_laz_copy: bool = False
    export_profile: str = "profile_a_extended_1_4"
    preserve_existing_extra_bytes: bool = True
    strict_waveform_guard: bool = True

    def __post_init__(self) -> None:
        if self.export_profile not in VALID_EXPORT_PROFILES:
            raise ValueError(
                f"Invalid export_profile {self.export_profile!r}; "
                f"expected one of {sorted(VALID_EXPORT_PROFILES)}"
            )


@dataclass
class StagesConfig:
    enable_inspection: bool = True
    enable_anomaly_flags: bool = True
    enable_ground_and_hag: bool = True
    enable_dales_spt: bool = True
    enable_gridnet: bool = False
    enable_geometry_refinement: bool = True
    enable_wire_extraction: bool = True
    enable_fusion: bool = True
    enable_export: bool = True
    enable_preservation_check: bool = True
    use_stage_cache: bool = True


@dataclass
class ProductionConfig:
    project_name: str = "SPTinVisualizer_v8"
    version: str = "8.0.0"
    architecture_revision: str = "3.1"
    target_gpu: str = "NVIDIA T4 16 GB"
    mpl_backend: str = "Agg"
    input: InputProfileConfig = field(default_factory=InputProfileConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    stages: StagesConfig = field(default_factory=StagesConfig)
    subconfigs: dict[str, str] = field(default_factory=dict)
    geometry: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.architecture_revision != "3.1":
            raise ValueError(
                f"Unsupported architecture_revision {self.architecture_revision!r}; expected '3.1'."
            )


@dataclass
class DalesSPTConfig:
    name: str = "dales_spt_v3_1_0"
    repository: str = "https://github.com/drprojects/superpoint_transformer"
    release_tag: str = "v3.1.0"
    hf_repo_id: str = "superpoint-transformer/checkpoints"
    hf_checkpoint_path: str = "spt/spt-2_dales.ckpt"
    official_datamodule_config: str = "configs/datamodule/semantic/dales.yaml"
    official_experiment_config: str = "configs/experiment/semantic/dales_11g.yaml"
    official_dataset_module: str = "src/datasets/dales.py"
    official_output_module: str = "src/utils/output_semantic.py"
    gridnet_enabled: bool = False
    partition_features: tuple[str, ...] = (
        "linearity",
        "planarity",
        "scattering",
        "elevation",
    )
    point_features: tuple[str, ...] = (
        "intensity",
        "linearity",
        "planarity",
        "scattering",
        "verticality",
        "elevation",
    )
    nir_required: bool = False
    rgb_used_as_input: bool = False
    returns_used_as_input: bool = False
    preserve_raw_intensity: bool = True
    verify_loader_normalization_at_runtime: bool = True
    reference_clip_max: float = 60000.0
    reference_divisor: float = 60000.0
    use_official_pre_transform: bool = True
    load_full_res_idx: bool = True
    fail_on_empty_graph: bool = True
    tile_size_m: float = 100.0
    tile_overlap_m: float = 10.0
    min_points_per_tile: int = 100
    device: str = "cuda"
    eval_mode: bool = True
    use_inference_mode: bool = True
    retain_per_point_logits: bool = True
    restore_via_official_full_res_api: bool = True
    low_confidence_threshold: float = 0.50
    dales_native_classes: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.load_full_res_idx:
            raise ValueError("Revision 3.1 requires load_full_res_idx=True.")
        if not self.fail_on_empty_graph:
            raise ValueError("Revision 3.1 forbids bypassing empty graph assertions.")
        if not self.preserve_raw_intensity:
            raise ValueError("Raw LAS intensity must never be mutated in place.")
        if self.tile_size_m <= 0 or self.tile_overlap_m < 0:
            raise ValueError("tile_size_m must be > 0 and tile_overlap_m must be >= 0.")
        if self.tile_overlap_m >= self.tile_size_m:
            raise ValueError("tile_overlap_m must be strictly smaller than tile_size_m.")
        if not (0.0 <= self.low_confidence_threshold <= 1.0):
            raise ValueError("low_confidence_threshold must be in [0, 1].")


@dataclass
class GroundConfig:
    non_destructive: bool = True
    elm: dict[str, Any] = field(default_factory=dict)
    statistical_outlier: dict[str, Any] = field(default_factory=dict)
    protect_sparse_elevated_returns: bool = True
    smrf: dict[str, Any] = field(default_factory=dict)
    csf: dict[str, Any] = field(default_factory=dict)
    dtm_resolution_m: float = 0.5
    max_nearest_ground_distance_m: float = 5.0
    min_triangle_area_m2: float = 1.0e-6
    allow_outside_bbox_fallback: bool = True
    store_invalid_as_nan: bool = True

    def __post_init__(self) -> None:
        if not self.non_destructive:
            raise ValueError("Ground/anomaly processing must be strictly non_destructive=True.")
        if not self.store_invalid_as_nan:
            raise ValueError("Invalid HAG must be stored as NaN (store_invalid_as_nan=True).")
        if self.dtm_resolution_m <= 0:
            raise ValueError("dtm_resolution_m must be > 0.")
        if self.max_nearest_ground_distance_m <= 0:
            raise ValueError("max_nearest_ground_distance_m must be > 0.")
        if self.min_triangle_area_m2 <= 0:
            raise ValueError("min_triangle_area_m2 must be > 0.")


@dataclass
class FusionConfig:
    preserve_dales_ground_as_parent: bool = True
    preserve_dales_pole_as_parent: bool = True
    forbid_blind_probability_averaging: bool = True
    forbid_unvalidated_parent_splitting: bool = True
    require_labelled_calibration_data: bool = True
    dales_temperature: float = 1.0
    gridnet_temperature: float = 1.0
    dales_spt_enabled: bool = True
    gridnet_enabled: bool = False
    geometry_refinement_enabled: bool = True
    wire_extraction_enabled: bool = True
    min_accept_confidence: float = 0.45
    high_disagreement_threshold: float = 0.35
    ground_agreement_boost: float = 0.15
    building_geometry_min_score: float = 0.60
    wire_catenary_min_score: float = 0.65
    support_geometry_min_score: float = 0.60
    road_intensity_and_flatness_required: bool = True
    vegetation_low_max_m: float = 0.5
    vegetation_medium_max_m: float = 2.0
    fallback_class_code: int = 1

    def __post_init__(self) -> None:
        if not self.preserve_dales_ground_as_parent or not self.preserve_dales_pole_as_parent:
            raise ValueError("DALES Ground and Pole must remain parent-level evidence.")
        if not self.forbid_blind_probability_averaging:
            raise ValueError("Revision 3.1 forbids blind probability averaging.")
        if not self.forbid_unvalidated_parent_splitting:
            raise ValueError("Revision 3.1 forbids unvalidated parent-class splitting.")
        if self.dales_temperature <= 0 or self.gridnet_temperature <= 0:
            raise ValueError("Calibration temperatures must be strictly positive.")
        if self.vegetation_low_max_m <= 0 or self.vegetation_medium_max_m <= self.vegetation_low_max_m:
            raise ValueError("Expected 0 < vegetation_low_max_m < vegetation_medium_max_m.")
        if self.fallback_class_code not in ALLOWED_ASPRS_CODES:
            raise ValueError(
                f"fallback_class_code {self.fallback_class_code} is not an allowed ASPRS code."
            )


@dataclass
class ProjectConfigBundle:
    production: ProductionConfig
    dales_spt: DalesSPTConfig
    ground: GroundConfig
    fusion: FusionConfig


def load_production_config(config_path: str | Path) -> ProductionConfig:
    """Load and validate configs/production.yaml."""
    raw = load_yaml(config_path)
    proj = raw.get("project", {})
    inp = raw.get("input", {})
    out = raw.get("output", {})
    stg = raw.get("stages", {})
    return ProductionConfig(
        project_name=str(proj.get("name", "SPTinVisualizer_v8")),
        version=str(proj.get("version", "8.0.0")),
        architecture_revision=str(proj.get("architecture_revision", "3.1")),
        target_gpu=str(proj.get("target_gpu", "NVIDIA T4 16 GB")),
        mpl_backend=str(proj.get("mpl_backend", "Agg")),
        input=InputProfileConfig(**inp),
        output=OutputConfig(**out),
        stages=StagesConfig(**stg),
        subconfigs=dict(raw.get("subconfigs", {})),
        geometry=dict(raw.get("geometry", {})),
    )


def load_dales_config(config_path: str | Path) -> DalesSPTConfig:
    """Load and validate configs/dales_spt.yaml."""
    raw = load_yaml(config_path)
    model = raw.get("model", {})
    feats = raw.get("features", {})
    inten = raw.get("intensity", {})
    prep = raw.get("preprocessing", {})
    inf = raw.get("inference", {})
    native = {int(k): str(v) for k, v in raw.get("dales_native_classes", {}).items()}
    return DalesSPTConfig(
        name=str(model.get("name", "dales_spt_v3_1_0")),
        repository=str(model.get("repository", "https://github.com/drprojects/superpoint_transformer")),
        release_tag=str(model.get("release_tag", "v3.1.0")),
        hf_repo_id=str(model.get("hf_repo_id", "superpoint-transformer/checkpoints")),
        hf_checkpoint_path=str(model.get("hf_checkpoint_path", "spt/spt-2_dales.ckpt")),
        official_datamodule_config=str(
            model.get("official_datamodule_config", "configs/datamodule/semantic/dales.yaml")
        ),
        official_experiment_config=str(
            model.get("official_experiment_config", "configs/experiment/semantic/dales_11g.yaml")
        ),
        official_dataset_module=str(model.get("official_dataset_module", "src/datasets/dales.py")),
        official_output_module=str(
            model.get("official_output_module", "src/utils/output_semantic.py")
        ),
        gridnet_enabled=bool(model.get("gridnet_enabled", False)),
        partition_features=tuple(feats.get("partition_features", ())),
        point_features=tuple(feats.get("point_features", ())),
        nir_required=bool(feats.get("nir_required", False)),
        rgb_used_as_input=bool(feats.get("rgb_used_as_input", False)),
        returns_used_as_input=bool(feats.get("returns_used_as_input", False)),
        preserve_raw_intensity=bool(inten.get("preserve_raw_intensity", True)),
        verify_loader_normalization_at_runtime=bool(
            inten.get("verify_loader_normalization_at_runtime", True)
        ),
        reference_clip_max=float(inten.get("reference_clip_max", 60000.0)),
        reference_divisor=float(inten.get("reference_divisor", 60000.0)),
        use_official_pre_transform=bool(prep.get("use_official_pre_transform", True)),
        load_full_res_idx=bool(prep.get("load_full_res_idx", True)),
        fail_on_empty_graph=bool(prep.get("fail_on_empty_graph", True)),
        tile_size_m=float(prep.get("tile_size_m", 100.0)),
        tile_overlap_m=float(prep.get("tile_overlap_m", 10.0)),
        min_points_per_tile=int(prep.get("min_points_per_tile", 100)),
        device=str(inf.get("device", "cuda")),
        eval_mode=bool(inf.get("eval_mode", True)),
        use_inference_mode=bool(inf.get("use_inference_mode", True)),
        retain_per_point_logits=bool(inf.get("retain_per_point_logits", True)),
        restore_via_official_full_res_api=bool(
            inf.get("restore_via_official_full_res_api", True)
        ),
        low_confidence_threshold=float(inf.get("low_confidence_threshold", 0.50)),
        dales_native_classes=native,
    )


def load_ground_config(config_path: str | Path) -> GroundConfig:
    """Load and validate configs/ground.yaml."""
    raw = load_yaml(config_path)
    anom = raw.get("anomaly_detection", {})
    dtm = raw.get("dtm", {})
    hag = raw.get("hag", {})
    return GroundConfig(
        non_destructive=bool(anom.get("non_destructive", True)),
        elm=dict(anom.get("elm", {})),
        statistical_outlier=dict(anom.get("statistical_outlier", {})),
        protect_sparse_elevated_returns=bool(
            anom.get("protect_sparse_elevated_returns", True)
        ),
        smrf=dict(raw.get("smrf", {})),
        csf=dict(raw.get("csf", {})),
        dtm_resolution_m=float(dtm.get("resolution_m", 0.5)),
        max_nearest_ground_distance_m=float(hag.get("max_nearest_ground_distance_m", 5.0)),
        min_triangle_area_m2=float(hag.get("min_triangle_area_m2", 1.0e-6)),
        allow_outside_bbox_fallback=bool(hag.get("allow_outside_bbox_fallback", True)),
        store_invalid_as_nan=bool(hag.get("store_invalid_as_nan", True)),
    )


def load_fusion_config(config_path: str | Path) -> FusionConfig:
    """Load and validate configs/fusion.yaml."""
    raw = load_yaml(config_path)
    ont = raw.get("ontology", {})
    cal = raw.get("calibration", {})
    spec = raw.get("specialists", {})
    rules = raw.get("resolution_rules", {})
    veg = rules.get("vegetation_hag_bands_m", {})
    return FusionConfig(
        preserve_dales_ground_as_parent=bool(ont.get("preserve_dales_ground_as_parent", True)),
        preserve_dales_pole_as_parent=bool(ont.get("preserve_dales_pole_as_parent", True)),
        forbid_blind_probability_averaging=bool(
            ont.get("forbid_blind_probability_averaging", True)
        ),
        forbid_unvalidated_parent_splitting=bool(
            ont.get("forbid_unvalidated_parent_splitting", True)
        ),
        require_labelled_calibration_data=bool(
            cal.get("require_labelled_calibration_data", True)
        ),
        dales_temperature=float(cal.get("dales_temperature", 1.0)),
        gridnet_temperature=float(cal.get("gridnet_temperature", 1.0)),
        dales_spt_enabled=bool(spec.get("dales_spt_enabled", True)),
        gridnet_enabled=bool(spec.get("gridnet_enabled", False)),
        geometry_refinement_enabled=bool(spec.get("geometry_refinement_enabled", True)),
        wire_extraction_enabled=bool(spec.get("wire_extraction_enabled", True)),
        min_accept_confidence=float(rules.get("min_accept_confidence", 0.45)),
        high_disagreement_threshold=float(rules.get("high_disagreement_threshold", 0.35)),
        ground_agreement_boost=float(rules.get("ground_agreement_boost", 0.15)),
        building_geometry_min_score=float(rules.get("building_geometry_min_score", 0.60)),
        wire_catenary_min_score=float(rules.get("wire_catenary_min_score", 0.65)),
        support_geometry_min_score=float(rules.get("support_geometry_min_score", 0.60)),
        road_intensity_and_flatness_required=bool(
            rules.get("road_intensity_and_flatness_required", True)
        ),
        vegetation_low_max_m=float(veg.get("low_max_m", 0.5)),
        vegetation_medium_max_m=float(veg.get("medium_max_m", 2.0)),
        fallback_class_code=int(rules.get("fallback_class_code", 1)),
    )


def load_all_configs(project_root: str | Path) -> ProjectConfigBundle:
    """Load and validate all four Revision 3.1 YAML configs from project_root."""
    root = Path(project_root)
    prod = load_production_config(root / "configs" / "production.yaml")
    dales_rel = prod.subconfigs.get("dales_spt", "configs/dales_spt.yaml")
    ground_rel = prod.subconfigs.get("ground", "configs/ground.yaml")
    fusion_rel = prod.subconfigs.get("fusion", "configs/fusion.yaml")
    return ProjectConfigBundle(
        production=prod,
        dales_spt=load_dales_config(root / dales_rel),
        ground=load_ground_config(root / ground_rel),
        fusion=load_fusion_config(root / fusion_rel),
    )
