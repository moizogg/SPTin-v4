"""End-to-end SPTinVisualizer v8.5 structural refinement pipeline & 4-config ablation runner.

Reuses cached DALES SPT (N, 8) and GridNet-HD (N, 11) probability arrays without
repeating GPU inference or overwriting any v8.4 baseline outputs.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..config.classes import ASPRS_CLASS_NAMES, AnomalyFlag, HAGValidState
from .catenary_corridor import (
    CatenaryCorridorResult,
    reconstruct_corridor_catenaries,
    save_catenary_models_json,
)
from .graph_crf import (
    GraphCRFResult,
    compute_class_transition_matrix,
    save_class_transition_matrix_csv,
    save_graph_refinement_report_json,
    solve_superpoint_graph_crf,
)
from .pcgrid_topology import (
    PCGridTopologyResult,
    build_pcgrid_corridor_topology,
    save_span_graph_npz,
    save_support_instances_npz,
)
from .superpoint_graph import (
    SuperpointGraph,
    build_superpoint_graph,
    save_superpoint_graph_npz,
)
from .support_instances import SupportRefinementResult, refine_support_instances

ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "config_1_v8_4_baseline": {
        "use_structural_cues": False,
        "use_vegetation_cues": False,
        "use_graph_inference": False,
    },
    "config_2_plus_support_catenary": {
        "use_structural_cues": True,
        "use_vegetation_cues": False,
        "use_graph_inference": False,
    },
    "config_3_plus_vegetation": {
        "use_structural_cues": True,
        "use_vegetation_cues": True,
        "use_graph_inference": False,
    },
    "config_4_full_v8_5_graph_crf": {
        "use_structural_cues": True,
        "use_vegetation_cues": True,
        "use_graph_inference": True,
    },
}


@dataclass
class V85PipelineResult:
    """Complete outputs, sidecar paths, and ablation summaries for v8.5."""

    topology: PCGridTopologyResult
    supports: SupportRefinementResult
    catenaries: CatenaryCorridorResult
    graph: SuperpointGraph
    final_crf: GraphCRFResult
    ablation_class_counts: dict[str, dict[int, int]]
    ablation_changed_vs_baseline: dict[str, int]
    stage_timings_s: dict[str, float]
    sidecar_paths: dict[str, str] = field(default_factory=dict)


def _format_ablation_markdown(
    n_points: int,
    ablation_counts: Mapping[str, Mapping[int, int]],
    changed_counts: Mapping[str, int],
    timings: Mapping[str, float],
    graph_diag: Mapping[str, Any],
    crf_diag: Mapping[str, Any],
) -> str:
    """Render concise Markdown ablation report."""
    all_classes = sorted({c for cnts in ablation_counts.values() for c in cnts})
    cfg_names = list(ablation_counts.keys())

    lines = [
        "# SPTinVisualizer v8.5 — Ablation Report",
        "",
        f"- **Total Points:** {n_points:,}",
        f"- **Superpoints:** {graph_diag.get('n_superpoints', 0):,} "
        f"(Spatial edges: {graph_diag.get('n_spatial_edges', 0):,}, "
        f"Topology edges: {graph_diag.get('n_topology_edges', 0):,})",
        f"- **CRF Convergence:** converged={crf_diag.get('converged')} "
        f"in {crf_diag.get('n_iterations', 0)} iterations "
        f"(max delta={crf_diag.get('max_final_delta', 0.0):.6f})",
        "- **Calibration Honesty:** DALES and GridNet-HD probabilities are uncalibrated softmax scores; "
        "no ground-truth labels were used for supervised calibration.",
        "",
        "## Class Distribution Across 4 Ablation Configurations",
        "",
        "| ASPRS Class | " + " | ".join(cfg_names) + " |",
        "| :--- | " + " | ".join([":---:" for _ in cfg_names]) + " |",
    ]
    for c in all_classes:
        name = ASPRS_CLASS_NAMES.get(c, f"Class {c}")
        row = [f"{c} ({name})"] + [f"{ablation_counts[k].get(c, 0):,}" for k in cfg_names]
        lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            "## Points Changed vs. Config 1 Baseline",
            "",
            "| Configuration | Points Reassigned | % of Cloud |",
            "| :--- | :---: | :---: |",
        ]
    )
    for k in cfg_names:
        ch = changed_counts.get(k, 0)
        pct = 100.0 * ch / max(n_points, 1)
        lines.append(f"| `{k}` | {ch:,} | {pct:.3f}% |")

    lines.extend(
        [
            "",
            "## Stage Timings (Seconds)",
            "",
            "| Stage | Elapsed (s) |",
            "| :--- | :---: |",
        ]
    )
    for st, sec in timings.items():
        lines.append(f"| `{st}` | {sec:.3f} |")
    lines.append("")
    return "\n".join(lines)


def run_v8_5_structural_refinement(
    xyz: np.ndarray,
    hag: np.ndarray,
    ground_mask: Optional[np.ndarray] = None,
    dales_probs: Optional[np.ndarray] = None,
    gridnet_probs: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    return_number: Optional[np.ndarray] = None,
    number_of_returns: Optional[np.ndarray] = None,
    baseline_asprs: Optional[np.ndarray] = None,
    sidecar_dir: Optional[str | Path] = None,
    run_ablations: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
    pcgrid_config: Optional[Mapping[str, Any]] = None,
    support_config: Optional[Mapping[str, Any]] = None,
    catenary_config: Optional[Mapping[str, Any]] = None,
    graph_config: Optional[Mapping[str, Any]] = None,
    crf_config: Optional[Mapping[str, Any]] = None,
) -> V85PipelineResult:
    """Execute Stages A -> C -> B -> E/D in memory-bounded order with optional sidecar export."""

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    timings: dict[str, float] = {}
    sidecars: dict[str, str] = {}
    out_dir = Path(sidecar_dir) if sidecar_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Stage A: Sparse PCGrid 2D/3D clustering & corridor topology
    _log("[Stage A] Running sparse PCGrid 2D/3D clustering & corridor topology...")
    t0 = time.perf_counter()
    topo = build_pcgrid_corridor_topology(
        xyz=xyz,
        hag=hag,
        dales_probs=dales_probs,
        gridnet_probs=gridnet_probs,
        config=pcgrid_config,
    )
    timings["stage_a_pcgrid_topology"] = time.perf_counter() - t0
    if out_dir is not None:
        sidecars["support_instances_npz"] = str(
            save_support_instances_npz(
                out_dir / "support_instances.npz",
                topo.support_ids_per_point,
                topo.supports,
            )
        )
        sidecars["span_graph_npz"] = str(
            save_span_graph_npz(out_dir / "span_graph.npz", topo.spans)
        )

    # Stage C: Bottom-up grounded pole & tower instance refinement
    _log("[Stage C] Refining grounded pole & lattice tower instances...")
    t0 = time.perf_counter()
    supp = refine_support_instances(
        xyz=xyz,
        hag=hag,
        support_candidates=topo.supports,
        support_ids_per_point=topo.support_ids_per_point,
        spans=topo.spans,
        dales_probs=dales_probs,
        gridnet_probs=gridnet_probs,
        config=support_config,
    )
    timings["stage_c_support_refinement"] = time.perf_counter() - t0
    if out_dir is not None:
        sidecars["support_instances_npz"] = str(
            save_support_instances_npz(
                out_dir / "support_instances.npz",
                topo.support_ids_per_point,
                topo.supports,
                extra_arrays={
                    "refined_object_id_per_point": supp.object_id_per_point,
                    "refined_asset_type_per_point": supp.asset_type_per_point,
                },
            )
        )

    # Stage B: Global per-span 3D catenary reconstruction
    _log("[Stage B] Fitting per-span 3D catenaries with evidence-gated envelope...")
    t0 = time.perf_counter()
    cat = reconstruct_corridor_catenaries(
        xyz=xyz,
        hag=hag,
        supports=topo.supports,
        spans=topo.spans,
        dales_probs=dales_probs,
        gridnet_probs=gridnet_probs,
        support_object_ids=supp.object_id_per_point,
        support_asset_types=supp.asset_type_per_point,
        conductor_cluster_ids=topo.conductor_cluster_per_point,
        config=catenary_config,
    )
    timings["stage_b_catenary_corridor"] = time.perf_counter() - t0
    if out_dir is not None:
        sidecars["catenary_models_json"] = str(
            save_catenary_models_json(out_dir / "catenary_models.json", cat.curves)
        )

    # Stage D.1 + Stage E: Sparse superpoint graph & multi-cue vegetation evidence
    _log("[Stage D/E] Building sparse superpoint graph & vegetation evidence...")
    t0 = time.perf_counter()
    sp_graph = build_superpoint_graph(
        xyz=xyz,
        hag=hag,
        ground_mask=ground_mask,
        dales_probs=dales_probs,
        gridnet_probs=gridnet_probs,
        rgb=rgb,
        return_number=return_number,
        number_of_returns=number_of_returns,
        support_result=supp,
        catenary_result=cat,
        config=graph_config,
    )
    timings["stage_de_superpoint_graph"] = time.perf_counter() - t0
    if out_dir is not None:
        sidecars["superpoint_graph_npz"] = str(
            save_superpoint_graph_npz(out_dir / "superpoint_graph.npz", sp_graph)
        )

    # Stage D.2: Ablation runs + Full v8.5 sparse CRF/MRF optimization
    ablation_counts: dict[str, dict[int, int]] = {}
    ablation_changed: dict[str, int] = {}
    ref_baseline: Optional[np.ndarray] = (
        np.asarray(baseline_asprs, dtype=np.uint8) if baseline_asprs is not None else None
    )
    final_crf: Optional[GraphCRFResult] = None

    configs_to_run = (
        list(ABLATION_CONFIGS.items())
        if run_ablations
        else [("config_4_full_v8_5_graph_crf", ABLATION_CONFIGS["config_4_full_v8_5_graph_crf"])]
    )

    t0 = time.perf_counter()
    for cfg_name, overrides in configs_to_run:
        _log(f"[Stage D] Solving CRF ablation: {cfg_name}...")
        merged = dict(crf_config) if crf_config else {}
        merged.update(overrides)
        res = solve_superpoint_graph_crf(sp_graph, hag=hag, config=merged)
        uniq, cnts = np.unique(res.point_asprs_class, return_counts=True)
        ablation_counts[cfg_name] = {int(c): int(n) for c, n in zip(uniq, cnts)}
        if ref_baseline is None:
            ref_baseline = res.point_asprs_class.copy()
        ablation_changed[cfg_name] = int(np.sum(res.point_asprs_class != ref_baseline))
        if cfg_name == "config_4_full_v8_5_graph_crf":
            final_crf = res
        else:
            del res
            gc.collect()
    timings["stage_d_crf_and_ablations"] = time.perf_counter() - t0

    assert final_crf is not None

    if out_dir is not None:
        sidecars["graph_refinement_report_json"] = str(
            save_graph_refinement_report_json(
                out_dir / "graph_refinement_report.json",
                final_crf,
                sp_graph,
                extra={
                    "stage_timings_s": timings,
                    "topology_diagnostics": topo.diagnostics,
                    "support_diagnostics": supp.diagnostics,
                    "catenary_diagnostics": cat.diagnostics,
                    "vegetation_diagnostics": sp_graph.veg_evidence.diagnostics,
                },
            )
        )
        if ref_baseline is not None:
            sidecars["class_transition_matrix_csv"] = str(
                save_class_transition_matrix_csv(
                    out_dir / "class_transition_matrix.csv",
                    ref_baseline,
                    final_crf.point_asprs_class,
                )
            )
        ab_md = _format_ablation_markdown(
            n_points=int(xyz.shape[0]),
            ablation_counts=ablation_counts,
            changed_counts=ablation_changed,
            timings=timings,
            graph_diag=sp_graph.diagnostics,
            crf_diag=final_crf.diagnostics,
        )
        ab_path = out_dir / "ablation_report.md"
        ab_path.write_text(ab_md, encoding="utf-8")
        sidecars["ablation_report_md"] = str(ab_path)

    return V85PipelineResult(
        topology=topo,
        supports=supp,
        catenaries=cat,
        graph=sp_graph,
        final_crf=final_crf,
        ablation_class_counts=ablation_counts,
        ablation_changed_vs_baseline=ablation_changed,
        stage_timings_s=timings,
        sidecar_paths=sidecars,
    )
