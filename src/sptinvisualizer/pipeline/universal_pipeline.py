"""Universal_V1 Modality-Aware Point Cloud Classification Pipeline.

Executes incrementally behind a versioned pipeline entry point without
modifying or overwriting existing v8.4 / v8.5 code or outputs.
Guarantees bit-exact XYZ preservation, full point count preservation,
Extra Bytes provenance, and structured QA reporting.
"""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..buildings.building_structure import BuildingStructureConfig, BuildingStructureResult, run_building_structure_engine
from ..fusion.universal_evidence import (
    DEFAULT_EXPERT_CONTRACTS,
    ExpertOutput,
    SharedEvidenceTable,
    build_shared_evidence,
    compute_modality_vegetation_evidence,
    resolve_universal_asprs,
)
from ..ground.ground_engine import GroundEngineConfig, GroundEngineResult, run_ground_engine, save_ground_qa_figures
from ..io.las_reader import LASData, read_las
from ..io.las_writer import write_las
from ..io.preservation import PreservationReport, verify_point_preservation
from ..modality.modality_profiler import (
    FeatureContract,
    ModalityConfig,
    ModalityProfile,
    ModalityRouter,
    RoutingDecision,
    profile_las_data,
)


@dataclass
class UniversalPipelineConfig:
    """Top-level configuration for SPTinVisualizer Universal V1."""

    modality: ModalityConfig = field(default_factory=ModalityConfig)
    ground: GroundEngineConfig = field(default_factory=GroundEngineConfig)
    buildings: BuildingStructureConfig = field(default_factory=BuildingStructureConfig)
    enable_ground_engine: bool = True
    enable_building_structure: bool = True
    enable_vegetation_evidence: bool = True
    enable_qa_plots: bool = True
    low_veg_max_m: float = 0.5
    med_veg_max_m: float = 2.0
    min_veg_score: float = 0.38
    min_hag_reliability_for_veg_bands: float = 0.45
    output_suffix: str = "_Universal_V1_Refined.las"


@dataclass
class UniversalRunResult:
    """Outputs and diagnostics from a Universal V1 pipeline execution."""

    profile: ModalityProfile
    routing: RoutingDecision
    ground: GroundEngineResult
    buildings: BuildingStructureResult
    evidence: SharedEvidenceTable
    classification: np.ndarray
    classification_source: np.ndarray
    output_las_path: Path | None
    report_path: Path | None
    preservation: PreservationReport | None
    report: dict[str, Any]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UniversalPipeline:
    """Modality-aware ASPRS classification pipeline with strict point preservation."""

    def __init__(
        self,
        config: UniversalPipelineConfig | None = None,
        contracts: Sequence[FeatureContract] = DEFAULT_EXPERT_CONTRACTS,
    ) -> None:
        self.config = config or UniversalPipelineConfig()
        self.router = ModalityRouter(contracts)

    def run_on_las_data(
        self,
        las: LASData,
        output_dir: str | Path | None = None,
        input_name: str = "in_memory.las",
        input_sha256: str = "in_memory",
        extra_experts: Sequence[ExpertOutput] = (),
        preliminary_building_prior: np.ndarray | None = None,
        preliminary_veg_prior: np.ndarray | None = None,
    ) -> UniversalRunResult:
        """Execute Universal V1 on an in-memory LASData object and optionally export."""
        cfg = self.config
        timings: dict[str, float] = {}
        tracemalloc.start()

        # Stage 1: Modality Profiler & Feature-Contract Router
        t0 = time.perf_counter()
        profile = profile_las_data(las, config=cfg.modality)
        routing = self.router.route(profile)
        timings["modality_profiler_s"] = round(time.perf_counter() - t0, 4)

        rgb_arr = (
            np.column_stack([las.red, las.green, las.blue])
            if (las.red is not None and las.green is not None and las.blue is not None)
            else None
        )

        # Stage 2: Modality-Aware Roof-Immune Ground & HAG Engine
        t0 = time.perf_counter()
        ground_res = run_ground_engine(
            las.xyz,
            profile=profile,
            return_number=las.return_number,
            number_of_returns=las.number_of_returns,
            rgb=rgb_arr,
            preliminary_building_prior=preliminary_building_prior,
            preliminary_veg_prior=preliminary_veg_prior,
            config=cfg.ground,
        )
        timings["ground_engine_s"] = round(time.perf_counter() - t0, 4)

        # Stage 3: Multi-Orientation 3D Building Structure Engine
        t0 = time.perf_counter()
        bldg_res = run_building_structure_engine(
            las.xyz,
            hag=ground_res.hag,
            ground_mask=ground_res.ground_final_mask,
            hag_reliability=ground_res.hag_reliability,
            building_semantic_prior=preliminary_building_prior,
            veg_semantic_prior=preliminary_veg_prior,
            config=cfg.buildings,
        )
        timings["building_structure_s"] = round(time.perf_counter() - t0, 4)

        # Stage 4: Modality-Aware Vegetation Evidence
        t0 = time.perf_counter()
        veg_ex = compute_modality_vegetation_evidence(
            las.xyz,
            geom=bldg_res.geometry,
            ground_res=ground_res,
            profile=profile,
            rgb=rgb_arr,
            return_number=las.return_number,
            number_of_returns=las.number_of_returns,
        )
        timings["vegetation_evidence_s"] = round(time.perf_counter() - t0, 4)

        # Stage 5: Shared Evidence & Confidence-Aware ASPRS Resolution
        t0 = time.perf_counter()
        evidence = build_shared_evidence(
            profile=profile,
            ground_res=ground_res,
            bldg_res=bldg_res,
            veg_expert=veg_ex,
            extra_experts=extra_experts,
        )
        cls, cls_src = resolve_universal_asprs(
            evidence=evidence,
            ground_res=ground_res,
            bldg_res=bldg_res,
            low_veg_max_m=cfg.low_veg_max_m,
            med_veg_max_m=cfg.med_veg_max_m,
            min_veg_score=cfg.min_veg_score,
            min_hag_reliability_for_veg_bands=cfg.min_hag_reliability_for_veg_bands,
        )
        timings["evidence_resolution_s"] = round(time.perf_counter() - t0, 4)

        # Stage 6: Bit-Exact LAS Export, Preservation Check & Diagnostics
        out_las_path: Path | None = None
        report_path: Path | None = None
        preservation: PreservationReport | None = None

        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(input_name).stem
            out_las_path = out_dir / f"{stem}{cfg.output_suffix}"

            t0 = time.perf_counter()
            extra_dims = {
                "hag": np.nan_to_num(ground_res.hag, nan=-9999.0).astype(np.float32),
                "hag_source": ground_res.hag_source.astype(np.uint8),
                "hag_reliability": ground_res.hag_reliability.astype(np.float32),
                "ground_reliability": ground_res.ground_reliability.astype(np.float32),
                "building_id": bldg_res.building_id.astype(np.int32),
            }
            write_las(
                out_las_path,
                las,
                classification=cls,
                extra_bytes=extra_dims,
            )
            reopened = read_las(out_las_path)
            preservation = verify_point_preservation(las, reopened)
            timings["export_and_verify_s"] = round(time.perf_counter() - t0, 4)

            profile.save(out_dir / "modality_profile.json")
            if cfg.enable_qa_plots:
                save_ground_qa_figures(las.xyz, ground_res, out_dir / "ground_qa.png", rgb=rgb_arr)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        n = int(len(las.X))
        u_cls, c_cls = np.unique(cls, return_counts=True)
        class_counts = {str(int(k)): int(v) for k, v in zip(u_cls, c_cls)}
        class_pcts = {str(int(k)): round(float(v) / max(1, n) * 100.0, 3) for k, v in zip(u_cls, c_cls)}

        report: dict[str, Any] = {
            "pipeline_version": "Universal_V1",
            "input_filename": input_name,
            "input_sha256": input_sha256,
            "point_count": n,
            "modality": profile.modality,
            "modality_confidence": profile.modality_confidence,
            "recommended_branch": profile.recommended_processing_branch,
            "available_features": {
                "rgb": profile.rgb_available,
                "nir": profile.nir_available,
                "intensity": profile.intensity_available,
                "multi_return": profile.multi_return_available,
            },
            "experts_enabled": routing.enabled_experts,
            "experts_auxiliary": routing.auxiliary_experts,
            "experts_disabled": routing.disabled_experts,
            "ground_diagnostics": ground_res.diagnostics,
            "building_diagnostics": bldg_res.diagnostics,
            "vegetation_diagnostics": veg_ex.diagnostics,
            "asprs_class_counts": class_counts,
            "asprs_class_percentages": class_pcts,
            "unclassified_percentage": class_pcts.get("1", 0.0),
            "stage_timings_s": timings,
            "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
            "warnings": routing.warnings,
            "point_preservation": preservation.to_dict() if preservation is not None else None,
            "accuracy_note": (
                "No reference ground-truth labels supplied; class percentages reflect "
                "classification coverage, NOT verified accuracy."
            ),
        }

        if output_dir is not None:
            report_path = Path(output_dir) / "classification_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        return UniversalRunResult(
            profile=profile,
            routing=routing,
            ground=ground_res,
            buildings=bldg_res,
            evidence=evidence,
            classification=cls,
            classification_source=cls_src,
            output_las_path=out_las_path,
            report_path=report_path,
            preservation=preservation,
            report=report,
        )

    def run_on_file(
        self,
        input_path: str | Path,
        output_dir: str | Path,
    ) -> UniversalRunResult:
        """Read a LAS/LAZ file, run Universal V1, export, and verify preservation."""
        p = Path(input_path)
        las = read_las(p)
        sha = _sha256_file(p)
        return self.run_on_las_data(
            las,
            output_dir=output_dir,
            input_name=p.name,
            input_sha256=sha,
        )
