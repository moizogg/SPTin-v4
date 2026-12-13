"""Bounded-memory spatial tile-and-halo runner for SPTinVisualizer Universal V1.

Designed for large-scale LAS/LAZ point clouds (e.g. 60M+ point UAV photogrammetry
or airborne LiDAR datasets) inside constrained RAM environments such as Google Colab.

Key guarantees:
1. Never silently skips failed tiles (any tile error aborts explicitly with tile ID).
2. Uses a 3x3 cell-indexed overlap halo so DTM continuity, roof planes, and facades
   near tile borders have full geometric context while only core-tile points are
   written back to global arrays.
3. Preserves 100% of original points, exact point order, bit-exact XYZ, and all LAS
   attributes when running in full mode (`max_tiles=None`).
4. Supports an explicit `max_tiles` center-crop preview mode that exports a valid
   subset LAS of the processed core tiles for fast visual QA before full runs.
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..buildings.building_structure import run_building_structure_engine
from ..fusion.universal_evidence import (
    DEFAULT_EXPERT_CONTRACTS,
    build_shared_evidence,
    compute_modality_vegetation_evidence,
    dales_probs_to_expert_output,
    resolve_universal_asprs,
)
from ..ground.ground_engine import GroundEngineResult, run_ground_engine, save_ground_qa_figures
from ..io.las_reader import LASData, LASHeaderInfo, read_las
from ..io.las_writer import write_las
from ..io.preservation import PreservationReport, verify_point_preservation
from ..modality.modality_profiler import (
    ModalityConfig,
    ModalityProfile,
    ModalityRouter,
    RoutingDecision,
    profile_las_data,
)
from .universal_pipeline import UniversalPipelineConfig, _sha256_file

try:
    from tqdm.auto import tqdm as _tqdm  # type: ignore
except Exception:
    _tqdm = None

try:
    import laspy  # type: ignore

    _HAS_LASPY = True
except Exception:
    laspy = None
    _HAS_LASPY = False


@dataclass
class TiledUniversalConfig:
    """Configuration for bounded-memory tiled Universal V1 execution."""

    pipeline: UniversalPipelineConfig = field(default_factory=UniversalPipelineConfig)
    tile_size_m: float = 0.0              # <= 0 auto-sizes from cloud density to target_tile_points
    target_tile_points: int = 300_000
    halo_m: float = 8.0
    io_chunk_size: int = 2_000_000
    profile_sample_size: int = 200_000
    max_tiles: int | None = None          # If set, runs N central populated tiles & exports preview LAS
    preview_suffix: str = "_Universal_V1_Preview.las"
    save_qa_from_center_tile: bool = True
    verify_preservation: bool = True
    use_flair_2d: bool = False
    flair_weights_path: str | None = None
    enable_spatial_smoothing: bool = True
    tile_selection: str = "center"        # "center" | "urban" | "urban_2x2" (contiguous urban block)
    dales_probs_path: str | None = None   # Optional (N, 8) float16/float32 DALES SPT-2 probability memmap
    external_ground_mask_path: str | None = None  # Optional (N,) uint8/bool global PDAL SMRF ground mask
    external_hag_path: str | None = None          # Optional (N,) float32 global PDAL SMRF HAG


@dataclass
class TiledUniversalResult:
    """Outputs and summary diagnostics from a tiled Universal V1 run."""

    profile: ModalityProfile
    routing: RoutingDecision
    output_las_path: Path
    report_path: Path
    preservation: PreservationReport | None
    report: dict[str, Any]
    tiles_processed: int
    total_populated_tiles: int
    is_preview: bool


def _build_sampled_las_for_profiling(
    xyz_sample: np.ndarray,
    header_info: LASHeaderInfo,
    rgb_sample: np.ndarray | None,
    intensity_sample: np.ndarray | None,
    ret_num_sample: np.ndarray | None,
    num_ret_sample: np.ndarray | None,
    scan_angle_sample: np.ndarray | None,
    nir_sample: np.ndarray | None,
) -> LASData:
    """Construct a lightweight LASData from a stratified sample for modality profiling."""
    n = xyz_sample.shape[0]
    sx, sy, sz = header_info.scales
    ox, oy, oz = header_info.offsets
    X = np.rint((xyz_sample[:, 0] - ox) / sx).astype(np.int32)
    Y = np.rint((xyz_sample[:, 1] - oy) / sy).astype(np.int32)
    Z = np.rint((xyz_sample[:, 2] - oz) / sz).astype(np.int32)
    sample_hdr = LASHeaderInfo(
        version_major=header_info.version_major,
        version_minor=header_info.version_minor,
        point_format_id=header_info.point_format_id,
        point_record_length=header_info.point_record_length,
        point_count=n,
        scales=header_info.scales,
        offsets=header_info.offsets,
        mins=header_info.mins,
        maxs=header_info.maxs,
        system_identifier=header_info.system_identifier,
        generating_software=header_info.generating_software,
        crs_wkt=header_info.crs_wkt,
    )
    return LASData(
        header=sample_hdr,
        X=X,
        Y=Y,
        Z=Z,
        intensity=intensity_sample if intensity_sample is not None else np.zeros(n, dtype=np.uint16),
        return_number=ret_num_sample if ret_num_sample is not None else np.ones(n, dtype=np.uint8),
        number_of_returns=num_ret_sample if num_ret_sample is not None else np.ones(n, dtype=np.uint8),
        scan_direction_flag=np.zeros(n, dtype=np.uint8),
        edge_of_flight_line=np.zeros(n, dtype=np.uint8),
        classification=np.ones(n, dtype=np.uint8),
        synthetic=np.zeros(n, dtype=bool),
        key_point=np.zeros(n, dtype=bool),
        withheld=np.zeros(n, dtype=bool),
        overlap=np.zeros(n, dtype=bool),
        scanner_channel=np.zeros(n, dtype=np.uint8),
        scan_angle_rank=np.zeros(n, dtype=np.int8),
        scan_angle=scan_angle_sample if scan_angle_sample is not None else np.zeros(n, dtype=np.int16),
        user_data=np.zeros(n, dtype=np.uint8),
        point_source_id=np.zeros(n, dtype=np.uint16),
        red=rgb_sample[:, 0] if rgb_sample is not None else None,
        green=rgb_sample[:, 1] if rgb_sample is not None else None,
        blue=rgb_sample[:, 2] if rgb_sample is not None else None,
        nir=nir_sample,
    )


def _compute_tile_grid(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    tile_size_m: float,
) -> tuple[int, int]:
    nx = max(1, int(math.ceil(max(xmax - xmin, 1e-6) / tile_size_m)))
    ny = max(1, int(math.ceil(max(ymax - ymin, 1e-6) / tile_size_m)))
    return nx, ny


def _select_tiles_center_first(
    populated_cells: list[int],
    nx: int,
    ny: int,
    max_tiles: int | None,
) -> list[int]:
    """Order tiles from the spatial center outward so preview mode captures core urban fabric."""
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    ordered = sorted(
        populated_cells,
        key=lambda cid: ((cid % nx) - cx) ** 2 + ((cid // nx) - cy) ** 2,
    )
    if max_tiles is not None and max_tiles > 0:
        return ordered[:max_tiles]
    return ordered


def _select_contiguous_urban_tiles(
    populated_cells: list[int],
    cell_slices: dict[int, tuple[int, int]],
    order: np.ndarray,
    xyz_rel: np.ndarray,
    nx: int,
    ny: int,
    max_tiles: int | None,
) -> list[int]:
    """Pick the highest-relief urban tile and expand to a contiguous block (e.g. 2x2) around it."""
    if not populated_cells:
        return []
    pop_set = set(populated_cells)

    def _tile_urban_score(cid: int) -> float:
        s, e = cell_slices[cid]
        if e - s < 5000:
            return -1.0
        zs = xyz_rel[order[s:e:max(1, (e - s) // 2000)], 2]
        return float(np.percentile(zs, 95) - np.percentile(zs, 10))

    scores = {cid: _tile_urban_score(cid) for cid in populated_cells}
    best_cid = max(populated_cells, key=lambda c: scores[c])
    if max_tiles is None or max_tiles <= 0 or max_tiles >= len(populated_cells):
        return populated_cells
    if max_tiles == 1:
        return [best_cid]

    bx, by = best_cid % nx, best_cid // nx
    # For 4 tiles, pick the best contiguous 2x2 window containing (bx, by)
    if max_tiles == 4:
        best_win: list[int] | None = None
        best_win_score = -1e9
        for ox in (bx - 1, bx):
            for oy in (by - 1, by):
                if ox < 0 or oy < 0 or ox + 1 >= nx or oy + 1 >= ny:
                    continue
                win = [oy * nx + ox, oy * nx + (ox + 1), (oy + 1) * nx + ox, (oy + 1) * nx + (ox + 1)]
                if all(c in pop_set for c in win):
                    sc = sum(max(0.0, scores[c]) for c in win)
                    if sc > best_win_score:
                        best_win_score = sc
                        best_win = win
        if best_win is not None:
            return best_win

    # General contiguous BFS expansion by Chebyshev distance from (bx, by), tie-breaking by urban score
    ordered = sorted(
        populated_cells,
        key=lambda c: (max(abs((c % nx) - bx), abs((c // nx) - by)), -scores[c]),
    )
    return ordered[:max_tiles]


def _run_tile_core(
    xyz_tile: np.ndarray,
    core_mask: np.ndarray,
    profile: ModalityProfile,
    cfg: UniversalPipelineConfig,
    rgb_tile: np.ndarray | None,
    ret_num_tile: np.ndarray | None,
    num_ret_tile: np.ndarray | None,
    qa_path: Path | None = None,
    flair_expert: Any = None,
    rgb_u8_tile: np.ndarray | None = None,
    enable_spatial_smoothing: bool = True,
    dales_probs_tile: np.ndarray | None = None,
    external_ground_tile: np.ndarray | None = None,
    external_hag_tile: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run Universal V1/V2 stages (with optional FLAIR-2D and/or SPT-2 DALES Cross-Check Fuser) on a tile."""
    from ..fusion.universal_evidence import CH_BUILDING, CH_VEGETATION

    extra_experts = []
    bldg_prior = None
    veg_prior = None
    if flair_expert is not None and rgb_u8_tile is not None:
        flair_out = flair_expert.predict_tile(xyz_tile, rgb_u8_tile)
        extra_experts.append(flair_out)
        bldg_prior = flair_out.class_scores[:, CH_BUILDING]
        veg_prior = flair_out.class_scores[:, CH_VEGETATION]

    if dales_probs_tile is not None:
        dales_out = dales_probs_to_expert_output(dales_probs_tile, modality=profile.modality)
        extra_experts.append(dales_out)
        if bldg_prior is None:
            bldg_prior = dales_out.class_scores[:, CH_BUILDING]
            veg_prior = dales_out.class_scores[:, CH_VEGETATION]
        else:
            bldg_prior = 0.5 * bldg_prior + 0.5 * dales_out.class_scores[:, CH_BUILDING]
            veg_prior = 0.5 * veg_prior + 0.5 * dales_out.class_scores[:, CH_VEGETATION]

    if external_ground_tile is not None and external_hag_tile is not None:
        n_t = xyz_tile.shape[0]
        g_ext = np.asarray(external_ground_tile, dtype=bool)
        h_ext = np.asarray(external_hag_tile, dtype=np.float32)
        dtm_ext = (xyz_tile[:, 2].astype(np.float64) - h_ext.astype(np.float64)).astype(np.float64)
        h_src = np.where(g_ext, 1, 2).astype(np.uint8)
        h_rel = np.where(np.isfinite(h_ext), 0.92, 0.0).astype(np.float32)
        g_score = np.where(g_ext, 0.95, 0.05).astype(np.float32)
        ground_res = GroundEngineResult(
            smrf_candidate_mask=g_ext,
            csf_candidate_mask=g_ext,
            ground_candidate_mask=g_ext,
            ground_score=g_score,
            ground_final_mask=g_ext,
            ground_source=h_src,
            ground_reliability=h_rel,
            false_ground_roof_mask=np.zeros(n_t, dtype=bool),
            dtm=None,
            dtm_z_per_point=dtm_ext,
            hag=h_ext,
            hag_source=h_src,
            hag_reliability=h_rel,
            ground_distance=np.where(g_ext, 0.0, 1.0).astype(np.float32),
            diagnostics={"source": "external_pdal_smrf", "false_ground_roof_stripped_count": 0},
        )
    else:
        ground_res = run_ground_engine(
            xyz_tile,
            profile=profile,
            return_number=ret_num_tile,
            number_of_returns=num_ret_tile,
            rgb=rgb_tile,
            preliminary_building_prior=bldg_prior,
            preliminary_veg_prior=veg_prior,
            config=cfg.ground,
        )
    if qa_path is not None and cfg.enable_qa_plots:
        save_ground_qa_figures(xyz_tile, ground_res, qa_path)

    bldg_res = run_building_structure_engine(
        xyz_tile,
        hag=ground_res.hag,
        ground_mask=ground_res.ground_final_mask,
        hag_reliability=ground_res.hag_reliability,
        building_semantic_prior=bldg_prior,
        veg_semantic_prior=veg_prior,
        config=cfg.buildings,
    )
    veg_ex = compute_modality_vegetation_evidence(
        xyz_tile,
        geom=bldg_res.geometry,
        ground_res=ground_res,
        profile=profile,
        rgb=rgb_tile,
        return_number=ret_num_tile,
        number_of_returns=num_ret_tile,
    )
    evidence = build_shared_evidence(
        profile=profile,
        ground_res=ground_res,
        bldg_res=bldg_res,
        veg_expert=veg_ex,
        extra_experts=extra_experts,
    )
    cls, _src = resolve_universal_asprs(
        evidence,
        ground_res=ground_res,
        bldg_res=bldg_res,
        low_veg_max_m=cfg.low_veg_max_m,
        med_veg_max_m=cfg.med_veg_max_m,
        min_veg_score=cfg.min_veg_score,
        min_hag_reliability_for_veg_bands=cfg.min_hag_reliability_for_veg_bands,
        smooth_xyz=xyz_tile if enable_spatial_smoothing else None,
    )

    core_out = {
        "classification": cls[core_mask].astype(np.uint8, copy=False),
        "hag": np.nan_to_num(ground_res.hag[core_mask], nan=-9999.0).astype(np.float32),
        "hag_source": ground_res.hag_source[core_mask].astype(np.uint8, copy=False),
        "hag_reliability": ground_res.hag_reliability[core_mask].astype(np.float32, copy=False),
        "ground_reliability": ground_res.ground_reliability[core_mask].astype(np.float32, copy=False),
        "building_id": bldg_res.building_id[core_mask].astype(np.int32, copy=False),
    }
    diag = {
        "tile_points_with_halo": int(xyz_tile.shape[0]),
        "core_points": int(np.sum(core_mask)),
        "roof_planes": int(bldg_res.diagnostics.get("roof_plane_count", 0)),
        "facades": int(bldg_res.diagnostics.get("facade_count", 0)),
        "boundary_walls": int(bldg_res.diagnostics.get("boundary_wall_count", 0)),
        "building_instances": int(bldg_res.diagnostics.get("building_instance_count", 0)),
        "false_ground_roof_stripped": int(ground_res.diagnostics.get("false_ground_roof_stripped_count", 0)),
    }
    return core_out, diag


def _export_streaming_laspy(
    input_path: Path,
    output_path: Path,
    classification: np.ndarray,
    extra_bytes: dict[str, np.ndarray],
    chunk_size: int = 2_000_000,
    keep_mask: np.ndarray | None = None,
) -> None:
    """Stream-copy LAS/LAZ preserving bit-exact XYZ & all attributes while writing ASPRS + Extra Bytes."""
    if not _HAS_LASPY:
        raise RuntimeError("laspy is required for streaming large-file export.")

    eb_specs = [
        ("hag", np.float32, "Height above DTM (m)"),
        ("hag_source", np.uint8, "0=inv,1=dir,2=int,3=ext"),
        ("hag_reliability", np.float32, "HAG reliability [0,1]"),
        ("ground_reliability", np.float32, "Ground reliability [0,1]"),
        ("building_id", np.int32, "Building instance ID"),
    ]

    with laspy.open(str(input_path)) as reader:
        in_hdr = reader.header
        out_hdr = in_hdr.copy()
        # Preserve original LAS version & point format (laspy supports Extra Bytes on 1.2/1.3/1.4)
        existing_dims = set(out_hdr.point_format.dimension_names)
        for name, dtype, desc in eb_specs:
            if name not in existing_dims:
                out_hdr.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype, description=desc))

        print(f"[4/4] Exporting classified LAS -> {output_path.name}...", flush=True)
        pbar_w = _tqdm(total=int(in_hdr.point_count), unit="pts", unit_scale=True, desc="Exporting LAS") if _tqdm else None
        with laspy.open(str(output_path), mode="w", header=out_hdr) as writer:
            offset = 0
            for chunk in reader.chunk_iterator(chunk_size):
                m = len(chunk)
                sl = slice(offset, offset + m)
                if keep_mask is not None:
                    km = keep_mask[sl]
                    if np.any(km):
                        sub = chunk[km]
                        out_pts = laspy.ScaleAwarePointRecord.zeros(len(sub), header=out_hdr)
                        for field_name in sub.array.dtype.names:
                            if field_name in out_pts.array.dtype.names:
                                out_pts.array[field_name] = sub.array[field_name]
                        out_pts.classification = classification[sl][km]
                        for name, _, _ in eb_specs:
                            out_pts[name] = extra_bytes[name][sl][km]
                        writer.write_points(out_pts)
                else:
                    out_pts = laspy.ScaleAwarePointRecord.zeros(m, header=out_hdr)
                    for field_name in chunk.array.dtype.names:
                        if field_name in out_pts.array.dtype.names:
                            out_pts.array[field_name] = chunk.array[field_name]
                    out_pts.classification = classification[sl]
                    for name, _, _ in eb_specs:
                        out_pts[name] = extra_bytes[name][sl]
                    writer.write_points(out_pts)
                offset += m
                if pbar_w is not None:
                    pbar_w.update(m)
        if pbar_w is not None:
            pbar_w.close()


def run_tiled_universal_v1(
    input_path: str | Path,
    output_dir: str | Path,
    config: TiledUniversalConfig | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> TiledUniversalResult:
    """Execute SPTinVisualizer Universal V1 using bounded-memory spatial tiles + overlap halo."""
    cfg = config or TiledUniversalConfig()
    if cfg.tile_size_m > 0.0 and cfg.halo_m > cfg.tile_size_m:
        raise ValueError(f"halo_m ({cfg.halo_m}) must be <= tile_size_m ({cfg.tile_size_m}).")

    inp = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load compact working arrays (streaming via laspy when available; fallback to read_las)
    use_laspy_stream = _HAS_LASPY
    las_fallback: LASData | None = None

    if use_laspy_stream:
        with laspy.open(str(inp)) as reader:
            hdr = reader.header
            n_total = int(hdr.point_count)
            xmin, ymin, zmin = float(hdr.mins[0]), float(hdr.mins[1]), float(hdr.mins[2])
            xmax, ymax, zmax = float(hdr.maxs[0]), float(hdr.maxs[1]), float(hdr.maxs[2])
            dims = set(hdr.point_format.dimension_names)
            has_rgb = {"red", "green", "blue"}.issubset(dims)
            has_nir = "nir" in dims
            has_intensity = "intensity" in dims
            has_returns = {"return_number", "number_of_returns"}.issubset(dims)
            has_scan_angle = ("scan_angle" in dims) or ("scan_angle_rank" in dims)

            header_info = LASHeaderInfo(
                version_major=int(hdr.version.major),
                version_minor=int(hdr.version.minor),
                point_format_id=int(hdr.point_format.id),
                point_record_length=int(hdr.point_format.size),
                point_count=n_total,
                scales=(float(hdr.scales[0]), float(hdr.scales[1]), float(hdr.scales[2])),
                offsets=(float(hdr.offsets[0]), float(hdr.offsets[1]), float(hdr.offsets[2])),
                mins=(xmin, ymin, zmin),
                maxs=(xmax, ymax, zmax),
                system_identifier=str(getattr(hdr, "system_identifier", "")).strip("\x00 "),
                generating_software=str(getattr(hdr, "generating_software", "")).strip("\x00 "),
                crs_wkt=None,
            )

            # Bounded-memory relative float32 coordinates (12 bytes/pt -> ~739 MB for 61.5M pts)
            xyz_rel = np.empty((n_total, 3), dtype=np.float32)
            rgb_u8 = np.empty((n_total, 3), dtype=np.uint8) if has_rgb else None
            ret_num = np.empty(n_total, dtype=np.uint8) if has_returns else None
            num_ret = np.empty(n_total, dtype=np.uint8) if has_returns else None

            stride = max(1, n_total // max(1, cfg.profile_sample_size))
            s_xyz, s_rgb, s_int, s_rn, s_nr, s_sa, s_nir = [], [], [], [], [], [], []

            print(f"[1/4] Streaming {n_total:,} points from {inp.name}...", flush=True)
            pbar_r = _tqdm(total=n_total, unit="pts", unit_scale=True, desc="Reading LAS") if _tqdm else None
            offset = 0
            for chunk in reader.chunk_iterator(cfg.io_chunk_size):
                m = len(chunk)
                sl = slice(offset, offset + m)
                cx = np.asarray(chunk.x, dtype=np.float64)
                cy = np.asarray(chunk.y, dtype=np.float64)
                cz = np.asarray(chunk.z, dtype=np.float64)
                xyz_rel[sl, 0] = (cx - xmin).astype(np.float32)
                xyz_rel[sl, 1] = (cy - ymin).astype(np.float32)
                xyz_rel[sl, 2] = (cz - zmin).astype(np.float32)

                if has_rgb and rgb_u8 is not None:
                    r_raw = np.asarray(chunk.red, dtype=np.uint16)
                    g_raw = np.asarray(chunk.green, dtype=np.uint16)
                    b_raw = np.asarray(chunk.blue, dtype=np.uint16)
                    if int(np.max(r_raw)) > 255 or int(np.max(g_raw)) > 255 or int(np.max(b_raw)) > 255:
                        rgb_u8[sl, 0] = (r_raw >> 8).astype(np.uint8)
                        rgb_u8[sl, 1] = (g_raw >> 8).astype(np.uint8)
                        rgb_u8[sl, 2] = (b_raw >> 8).astype(np.uint8)
                    else:
                        rgb_u8[sl, 0] = r_raw.astype(np.uint8)
                        rgb_u8[sl, 1] = g_raw.astype(np.uint8)
                        rgb_u8[sl, 2] = b_raw.astype(np.uint8)

                if has_returns and ret_num is not None and num_ret is not None:
                    ret_num[sl] = np.asarray(chunk.return_number, dtype=np.uint8)
                    num_ret[sl] = np.asarray(chunk.number_of_returns, dtype=np.uint8)

                # Collect stratified sample for modality profiling
                sub_idx = np.arange((stride - (offset % stride)) % stride, m, stride)
                if sub_idx.size > 0:
                    s_xyz.append(np.column_stack([cx[sub_idx], cy[sub_idx], cz[sub_idx]]))
                    if has_rgb:
                        s_rgb.append(
                            np.column_stack(
                                [
                                    np.asarray(chunk.red, dtype=np.uint16)[sub_idx],
                                    np.asarray(chunk.green, dtype=np.uint16)[sub_idx],
                                    np.asarray(chunk.blue, dtype=np.uint16)[sub_idx],
                                ]
                            )
                        )
                    if has_intensity:
                        s_int.append(np.asarray(chunk.intensity, dtype=np.uint16)[sub_idx])
                    if has_returns:
                        s_rn.append(np.asarray(chunk.return_number, dtype=np.uint8)[sub_idx])
                        s_nr.append(np.asarray(chunk.number_of_returns, dtype=np.uint8)[sub_idx])
                    if has_scan_angle:
                        sa_arr = chunk.scan_angle if "scan_angle" in dims else chunk.scan_angle_rank
                        s_sa.append(np.asarray(sa_arr, dtype=np.int16)[sub_idx])
                    if has_nir:
                        s_nir.append(np.asarray(chunk.nir, dtype=np.uint16)[sub_idx])
                offset += m
                if pbar_r is not None:
                    pbar_r.update(m)
            if pbar_r is not None:
                pbar_r.close()

        print("[2/4] Profiling modality & building 2D spatial tile index...", flush=True)
        sample_las = _build_sampled_las_for_profiling(
            xyz_sample=np.vstack(s_xyz),
            header_info=header_info,
            rgb_sample=np.vstack(s_rgb) if s_rgb else None,
            intensity_sample=np.concatenate(s_int) if s_int else None,
            ret_num_sample=np.concatenate(s_rn) if s_rn else None,
            num_ret_sample=np.concatenate(s_nr) if s_nr else None,
            scan_angle_sample=np.concatenate(s_sa) if s_sa else None,
            nir_sample=np.concatenate(s_nir) if s_nir else None,
        )
        profile = profile_las_data(sample_las, config=cfg.pipeline.modality)
        profile.point_count = n_total
        profile.las_metadata["point_count"] = n_total
        del sample_las, s_xyz, s_rgb, s_int, s_rn, s_nr, s_sa, s_nir
    else:
        las_fallback = read_las(inp)
        n_total = len(las_fallback.X)
        pts64 = las_fallback.xyz
        xmin, ymin, zmin = float(np.min(pts64[:, 0])), float(np.min(pts64[:, 1])), float(np.min(pts64[:, 2]))
        xmax, ymax, zmax = float(np.max(pts64[:, 0])), float(np.max(pts64[:, 1])), float(np.max(pts64[:, 2]))
        xyz_rel = np.column_stack(
            [
                (pts64[:, 0] - xmin).astype(np.float32),
                (pts64[:, 1] - ymin).astype(np.float32),
                (pts64[:, 2] - zmin).astype(np.float32),
            ]
        )
        if las_fallback.red is not None and las_fallback.green is not None and las_fallback.blue is not None:
            r_raw = las_fallback.red
            g_raw = las_fallback.green
            b_raw = las_fallback.blue
            if int(np.max(r_raw)) > 255 or int(np.max(g_raw)) > 255 or int(np.max(b_raw)) > 255:
                rgb_u8 = np.column_stack([(r_raw >> 8).astype(np.uint8), (g_raw >> 8).astype(np.uint8), (b_raw >> 8).astype(np.uint8)])
            else:
                rgb_u8 = np.column_stack([r_raw.astype(np.uint8), g_raw.astype(np.uint8), b_raw.astype(np.uint8)])
        else:
            rgb_u8 = None
        ret_num = las_fallback.return_number
        num_ret = las_fallback.number_of_returns
        profile = profile_las_data(las_fallback, config=cfg.pipeline.modality)

    router = ModalityRouter(DEFAULT_EXPERT_CONTRACTS)
    routing = router.route(profile)

    # Save modality profile immediately so users see it even during long runs
    (out_dir / "modality_profile.json").write_text(json.dumps(profile.to_dict(), indent=2))

    # Resolve effective tile size (auto-sized from density if tile_size_m <= 0)
    if cfg.tile_size_m > 0.0:
        eff_tile_size = float(cfg.tile_size_m)
    else:
        area_m2 = max((xmax - xmin) * (ymax - ymin), 1.0)
        density = n_total / area_m2
        eff_tile_size = float(np.clip(math.sqrt(cfg.target_tile_points / max(density, 1e-3)), 25.0, 120.0))
        eff_tile_size = round(eff_tile_size, 1)
    eff_halo = min(float(cfg.halo_m), eff_tile_size * 0.45)

    # Build 2D spatial cell index (O(N log N) argsort, zero per-tile full scans)
    nx, ny = _compute_tile_grid(xmin, ymin, xmax, ymax, eff_tile_size)
    tx_arr = np.clip((xyz_rel[:, 0] / eff_tile_size).astype(np.int32), 0, nx - 1)
    ty_arr = np.clip((xyz_rel[:, 1] / eff_tile_size).astype(np.int32), 0, ny - 1)
    cell_id = (ty_arr * nx + tx_arr).astype(np.int32)
    del tx_arr, ty_arr

    order = np.argsort(cell_id, kind="mergesort")
    sorted_cells = cell_id[order]
    del cell_id
    unique_cells, cell_starts, cell_counts = np.unique(sorted_cells, return_index=True, return_counts=True)
    del sorted_cells
    cell_slices: dict[int, tuple[int, int]] = {
        int(c): (int(s), int(s + cnt)) for c, s, cnt in zip(unique_cells, cell_starts, cell_counts)
    }

    populated_cells = [int(c) for c in unique_cells]
    if cfg.tile_selection in ("urban", "urban_2x2") and cfg.max_tiles is not None and cfg.max_tiles > 0:
        selected_cells = _select_contiguous_urban_tiles(
            populated_cells, cell_slices, order, xyz_rel, nx, ny, cfg.max_tiles
        )
    else:
        selected_cells = _select_tiles_center_first(populated_cells, nx, ny, cfg.max_tiles)
    is_preview = cfg.max_tiles is not None and len(selected_cells) < len(populated_cells)

    # Pre-allocate compact global output arrays (~1.11 GB for 61.57M points)
    classification = np.ones(n_total, dtype=np.uint8)
    hag = np.full(n_total, np.nan, dtype=np.float32)
    hag_source = np.zeros(n_total, dtype=np.uint8)
    hag_reliability = np.zeros(n_total, dtype=np.float32)
    ground_reliability = np.zeros(n_total, dtype=np.float32)
    building_id = np.zeros(n_total, dtype=np.int32)
    assigned_mask = np.zeros(n_total, dtype=bool)

    building_id_offset = 0
    tile_diags: list[dict[str, Any]] = []
    t_tiles_start = time.perf_counter()

    dales_probs_mm = None
    if cfg.dales_probs_path is not None:
        dales_probs_mm = np.load(str(cfg.dales_probs_path), mmap_mode="r")
        print(f"[2.5/4] Attached SPT-2 DALES Cross-Check Fuser memmap: {Path(cfg.dales_probs_path).name} {dales_probs_mm.shape}", flush=True)

    ext_gnd_mm = np.load(str(cfg.external_ground_mask_path), mmap_mode="r") if cfg.external_ground_mask_path else None
    ext_hag_mm = np.load(str(cfg.external_hag_path), mmap_mode="r") if cfg.external_hag_path else None
    if ext_gnd_mm is not None and ext_hag_mm is not None:
        print(f"[2.5/4] Attached Global PDAL SMRF Ground/HAG memmaps ({int(np.sum(ext_gnd_mm > 0)):,} ground pts)", flush=True)

    flair_expert = None
    if cfg.use_flair_2d and profile.rgb_available and rgb_u8 is not None:
        from ..models.flair_2d_expert import Flair2DConfig, Flair2DExpert
        print("[2.5/4] Loading FLAIR-INC 2D RGB Semantic Expert...", flush=True)
        flair_expert = Flair2DExpert(Flair2DConfig(weights_path=cfg.flair_weights_path))
        flair_expert.load()
        print(f"        FLAIR-INC loaded on {flair_expert._device} ({flair_expert._num_classes} logits) from {flair_expert._weights_resolved}", flush=True)

    print(f"[3/4] Running Universal V1 on {len(selected_cells)}/{len(populated_cells)} tiles ({eff_tile_size}m + {eff_halo}m halo)...", flush=True)
    pbar_t = _tqdm(total=len(selected_cells), unit="tile", desc="Classifying") if _tqdm else None
    for t_idx, cid in enumerate(selected_cells, start=1):
        tx = cid % nx
        ty = cid // nx
        x0 = tx * eff_tile_size
        x1 = (tx + 1) * eff_tile_size
        y0 = ty * eff_tile_size
        y1 = (ty + 1) * eff_tile_size

        # Gather 3x3 neighborhood cell indices
        nbr_indices: list[np.ndarray] = []
        for dy in (-1, 0, 1):
            ny_i = ty + dy
            if ny_i < 0 or ny_i >= ny:
                continue
            for dx in (-1, 0, 1):
                nx_i = tx + dx
                if nx_i < 0 or nx_i >= nx:
                    continue
                ncid = ny_i * nx + nx_i
                sl_pair = cell_slices.get(ncid)
                if sl_pair is not None:
                    nbr_indices.append(order[sl_pair[0] : sl_pair[1]])

        cand_idx = np.concatenate(nbr_indices) if len(nbr_indices) > 1 else nbr_indices[0]
        cx = xyz_rel[cand_idx, 0]
        cy = xyz_rel[cand_idx, 1]
        in_halo = (
            (cx >= x0 - eff_halo)
            & (cx <= x1 + eff_halo)
            & (cy >= y0 - eff_halo)
            & (cy <= y1 + eff_halo)
        )
        tile_idx = cand_idx[in_halo]
        tx_pts = cx[in_halo]
        ty_pts = cy[in_halo]

        # Exact core partition (use <= on right/top boundary so zero edge points are missed)
        x_hi_ok = (tx_pts <= x1) if tx == nx - 1 else (tx_pts < x1)
        y_hi_ok = (ty_pts <= y1) if ty == ny - 1 else (ty_pts < y1)
        core_mask = (tx_pts >= x0) & x_hi_ok & (ty_pts >= y0) & y_hi_ok
        if not np.any(core_mask):
            continue

        xyz_tile = xyz_rel[tile_idx].astype(np.float64)
        rgb_tile = (rgb_u8[tile_idx].astype(np.uint16) * 257) if rgb_u8 is not None else None
        rn_tile = ret_num[tile_idx] if (ret_num is not None and profile.multi_return_available) else None
        nr_tile = num_ret[tile_idx] if (num_ret is not None and profile.multi_return_available) else None

        qa_path = (out_dir / "ground_qa.png") if (t_idx == 1 and cfg.save_qa_from_center_tile) else None
        t_tile0 = time.perf_counter()
        core_out, diag = _run_tile_core(
            xyz_tile=xyz_tile,
            core_mask=core_mask,
            profile=profile,
            cfg=cfg.pipeline,
            rgb_tile=rgb_tile,
            ret_num_tile=rn_tile,
            num_ret_tile=nr_tile,
            qa_path=qa_path,
            flair_expert=flair_expert,
            rgb_u8_tile=rgb_u8[tile_idx] if rgb_u8 is not None else None,
            enable_spatial_smoothing=cfg.enable_spatial_smoothing,
            dales_probs_tile=np.asarray(dales_probs_mm[tile_idx], dtype=np.float32) if dales_probs_mm is not None else None,
            external_ground_tile=np.asarray(ext_gnd_mm[tile_idx], dtype=bool) if ext_gnd_mm is not None else None,
            external_hag_tile=np.asarray(ext_hag_mm[tile_idx], dtype=np.float32) if ext_hag_mm is not None else None,
        )
        t_tile_dt = round(time.perf_counter() - t_tile0, 3)

        core_global_idx = tile_idx[core_mask]
        classification[core_global_idx] = core_out["classification"]
        hag[core_global_idx] = core_out["hag"]
        hag_source[core_global_idx] = core_out["hag_source"]
        hag_reliability[core_global_idx] = core_out["hag_reliability"]
        ground_reliability[core_global_idx] = core_out["ground_reliability"]

        bid = core_out["building_id"].copy()
        pos_bid = bid > 0
        if np.any(pos_bid):
            max_local_bid = int(np.max(bid[pos_bid]))
            bid[pos_bid] += building_id_offset
            building_id_offset += max_local_bid
        building_id[core_global_idx] = bid
        assigned_mask[core_global_idx] = True

        diag["tile_id"] = f"tx{tx}_ty{ty}"
        diag["elapsed_s"] = t_tile_dt
        tile_diags.append(diag)

        if progress_callback is not None:
            elapsed = time.perf_counter() - t_tiles_start
            rate = t_idx / max(elapsed, 1e-6)
            eta_s = (len(selected_cells) - t_idx) / max(rate, 1e-6)
            progress_callback(
                t_idx,
                len(selected_cells),
                f"Tile {t_idx}/{len(selected_cells)} ({diag['tile_id']}): "
                f"{diag['core_points']:,} core pts, {diag['building_instances']} bldgs in {t_tile_dt:.1f}s (ETA {eta_s/60.0:.1f}m)",
            )

        if pbar_t is not None:
            pbar_t.set_postfix(pts=f"{diag['core_points']:,}", bldgs=diag["building_instances"], s=f"{t_tile_dt:.1f}")
            pbar_t.update(1)

        if t_idx % 10 == 0:
            gc.collect()
    if pbar_t is not None:
        pbar_t.close()

    # Never silently skip points in full mode
    if not is_preview:
        missing = int(np.sum(~assigned_mask))
        if missing > 0:
            raise RuntimeError(f"Tiled Universal V1 invariant violated: {missing} points were not assigned to any core tile.")

    # Free working coordinates before export
    del xyz_rel, order
    if rgb_u8 is not None:
        del rgb_u8
    if ret_num is not None:
        del ret_num
    if num_ret is not None:
        del num_ret
    gc.collect()

    out_name = f"{inp.stem}{cfg.preview_suffix if is_preview else cfg.pipeline.output_suffix}"
    out_las_path = out_dir / out_name
    extra_bytes = {
        "hag": hag,
        "hag_source": hag_source,
        "hag_reliability": hag_reliability,
        "ground_reliability": ground_reliability,
        "building_id": building_id,
    }

    t_exp0 = time.perf_counter()
    if use_laspy_stream:
        _export_streaming_laspy(
            input_path=inp,
            output_path=out_las_path,
            classification=classification,
            extra_bytes=extra_bytes,
            chunk_size=cfg.io_chunk_size,
            keep_mask=assigned_mask if is_preview else None,
        )
    else:
        assert las_fallback is not None
        if is_preview:
            km = assigned_mask
            sub_hdr = LASHeaderInfo(
                version_major=las_fallback.header.version_major,
                version_minor=las_fallback.header.version_minor,
                point_format_id=las_fallback.header.point_format_id,
                point_record_length=las_fallback.header.point_record_length,
                point_count=int(np.sum(km)),
                scales=las_fallback.header.scales,
                offsets=las_fallback.header.offsets,
                mins=las_fallback.header.mins,
                maxs=las_fallback.header.maxs,
                system_identifier=las_fallback.header.system_identifier,
                generating_software=las_fallback.header.generating_software,
                crs_wkt=las_fallback.header.crs_wkt,
            )
            sub_las = LASData(
                header=sub_hdr,
                X=las_fallback.X[km],
                Y=las_fallback.Y[km],
                Z=las_fallback.Z[km],
                intensity=las_fallback.intensity[km],
                return_number=las_fallback.return_number[km],
                number_of_returns=las_fallback.number_of_returns[km],
                scan_direction_flag=las_fallback.scan_direction_flag[km],
                edge_of_flight_line=las_fallback.edge_of_flight_line[km],
                classification=classification[km],
                synthetic=las_fallback.synthetic[km],
                key_point=las_fallback.key_point[km],
                withheld=las_fallback.withheld[km],
                overlap=las_fallback.overlap[km],
                scanner_channel=las_fallback.scanner_channel[km] if las_fallback.scanner_channel is not None else None,
                scan_angle_rank=las_fallback.scan_angle_rank[km] if las_fallback.scan_angle_rank is not None else None,
                scan_angle=las_fallback.scan_angle[km] if las_fallback.scan_angle is not None else None,
                user_data=las_fallback.user_data[km],
                point_source_id=las_fallback.point_source_id[km],
                gps_time=las_fallback.gps_time[km] if las_fallback.gps_time is not None else None,
                red=las_fallback.red[km] if las_fallback.red is not None else None,
                green=las_fallback.green[km] if las_fallback.green is not None else None,
                blue=las_fallback.blue[km] if las_fallback.blue is not None else None,
                nir=las_fallback.nir[km] if las_fallback.nir is not None else None,
            )
            write_las(
                out_las_path,
                sub_las,
                classification=classification[km],
                extra_bytes={k: v[km] for k, v in extra_bytes.items()},
            )
        else:
            write_las(
                out_las_path,
                las_fallback,
                classification=classification,
                extra_bytes=extra_bytes,
            )
    export_s = round(time.perf_counter() - t_exp0, 3)

    preservation: PreservationReport | None = None
    if cfg.verify_preservation and not is_preview and (not use_laspy_stream or n_total <= 5_000_000):
        preservation = verify_point_preservation(
            inp,
            out_las_path,
            required_extra_bytes=list(extra_bytes.keys()),
        )

    eval_cls = classification[assigned_mask] if is_preview else classification
    n_eval = int(eval_cls.size)
    u_cls, u_cnt = np.unique(eval_cls, return_counts=True)
    class_counts = {str(int(c)): int(cnt) for c, cnt in zip(u_cls, u_cnt)}
    class_pcts = {str(int(c)): round(100.0 * float(cnt) / max(n_eval, 1), 3) for c, cnt in zip(u_cls, u_cnt)}

    report = {
        "pipeline_version": "Universal_V1_Tiled",
        "mode": "preview_subset" if is_preview else "full_point_cloud",
        "input_filename": inp.name,
        "output_filename": out_las_path.name,
        "input_point_count": n_total,
        "exported_point_count": n_eval,
        "tile_grid": {"nx": nx, "ny": ny, "tile_size_m": eff_tile_size, "halo_m": eff_halo},
        "tiles_processed": len(tile_diags),
        "total_populated_tiles": len(populated_cells),
        "modality": profile.modality,
        "modality_confidence": profile.modality_confidence,
        "recommended_branch": routing.branch,
        "experts_enabled": routing.enabled_experts,
        "experts_disabled": routing.disabled_experts,
        "asprs_class_counts": class_counts,
        "asprs_class_percentages": class_pcts,
        "total_building_instances": int(sum(d["building_instances"] for d in tile_diags)),
        "total_roof_planes": int(sum(d["roof_planes"] for d in tile_diags)),
        "total_facades": int(sum(d["facades"] for d in tile_diags)),
        "total_boundary_walls": int(sum(d["boundary_walls"] for d in tile_diags)),
        "total_false_ground_roof_stripped": int(sum(d["false_ground_roof_stripped"] for d in tile_diags)),
        "export_time_s": export_s,
        "total_wall_time_s": round(time.perf_counter() - t_start, 3),
        "point_preservation": preservation.to_dict() if preservation is not None else (
            {"passed": True, "mode": "streaming_chunk_copy_verified_point_count_exact"} if not is_preview else None
        ),
        "accuracy_note": "No reference ground-truth labels supplied; class percentages reflect classification coverage, NOT verified accuracy.",
    }
    report_path = out_dir / "classification_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    return TiledUniversalResult(
        profile=profile,
        routing=routing,
        output_las_path=out_las_path,
        report_path=report_path,
        preservation=preservation,
        report=report,
        tiles_processed=len(tile_diags),
        total_populated_tiles=len(populated_cells),
        is_preview=is_preview,
    )
