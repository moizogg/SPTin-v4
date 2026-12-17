# sptin_v4/io_las.py
"""Read LAS/LAZ point clouds into a PipelineContext using laspy and V3.3 modality profiling."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def unit_factors(crs: Any) -> tuple[float, float]:
    """Return ``(xy_factor, z_factor)`` in metres per file unit for a pyproj CRS.

    Args:
        crs: ``pyproj.CRS`` object parsed from the LAS header, or ``None``.

    Returns:
        Tuple ``(xy_unit_factor, z_unit_factor)`` as floats (metres per input unit).
        Raises ``ValueError`` if ``crs`` is geographic (degrees) or if ``crs`` is
        ``None`` and ``C.ASSUME_METRES_IF_NO_CRS`` is False.
    """
    if crs is None:
        if C.ASSUME_METRES_IF_NO_CRS:
            logger.warning("no CRS, assuming metres")
            return (1.0, 1.0)
        raise ValueError("no CRS and ASSUME_METRES_IF_NO_CRS is False")

    horiz = crs.sub_crs_list[0] if getattr(crs, "is_compound", False) else crs
    if getattr(horiz, "is_geographic", False):
        logger.error("geographic coordinates are not supported")
        raise ValueError("geographic coordinates are not supported")

    xy_factor = float(horiz.axis_info[0].unit_conversion_factor)

    z_factor = xy_factor
    if getattr(crs, "is_compound", False) and len(crs.sub_crs_list) > 1:
        vert = None
        for sub in crs.sub_crs_list[1:]:
            if getattr(sub, "is_vertical", False):
                vert = sub
                break
        if vert is None:
            vert = crs.sub_crs_list[1]
        if getattr(vert, "axis_info", None):
            z_factor = float(vert.axis_info[0].unit_conversion_factor)

    return (xy_factor, z_factor)


def _import_v33_modality() -> tuple[Any, Any]:
    """Import V3.3 profile_las_data and LASHeaderInfo, adding ./src to sys.path if needed."""
    try:
        from sptinvisualizer.io.las_reader import LASHeaderInfo
        from sptinvisualizer.modality.modality_profiler import profile_las_data
        return profile_las_data, LASHeaderInfo
    except ModuleNotFoundError:
        src_dir = str(Path(__file__).resolve().parent.parent / "src")
        if os.path.isdir(src_dir) and src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from sptinvisualizer.io.las_reader import LASHeaderInfo
        from sptinvisualizer.modality.modality_profiler import profile_las_data
        return profile_las_data, LASHeaderInfo


def _scale_color_0_255(arr: np.ndarray) -> np.ndarray:
    """Convert raw LAS RGB or NIR channel(s) to float32 in 0..255."""
    out = np.asarray(arr, dtype=np.float32).copy()
    if out.size > 0 and float(np.max(out)) > 255.0:
        out /= np.float32(257.0)
    return out


def _profile_modality_from_las(
    las: Any,
    xyz: np.ndarray,
    dims: set[str],
    return_number: np.ndarray | None,
    number_of_returns: np.ndarray | None,
    intensity: np.ndarray | None,
    crs: Any,
) -> tuple[str, dict[str, Any]]:
    """Run V3.3 profile_las_data on already-loaded arrays and map to C.MODALITIES."""
    profile_las_data, LASHeaderInfo = _import_v33_modality()

    hdr = las.header
    mins = tuple(float(v) for v in xyz.min(axis=0))
    maxs = tuple(float(v) for v in xyz.max(axis=0))
    crs_wkt = crs.to_wkt() if crs is not None and hasattr(crs, "to_wkt") else None

    header_info = LASHeaderInfo(
        version_major=int(hdr.version.major),
        version_minor=int(hdr.version.minor),
        point_format_id=int(hdr.point_format.id),
        point_record_length=int(hdr.point_format.size),
        point_count=int(xyz.shape[0]),
        scales=tuple(float(v) for v in hdr.scales),
        offsets=tuple(float(v) for v in hdr.offsets),
        mins=mins,
        maxs=maxs,
        system_identifier=str(getattr(hdr, "system_identifier", "") or "").strip(),
        generating_software=str(getattr(hdr, "generating_software", "") or "").strip(),
        has_gps_time="gps_time" in dims,
        has_rgb={"red", "green", "blue"}.issubset(dims),
        has_nir="nir" in dims,
        crs_wkt=crs_wkt,
        backend="laspy",
    )

    scan_angle = np.asarray(las.scan_angle) if "scan_angle" in dims else None
    scan_angle_rank = np.asarray(las.scan_angle_rank) if "scan_angle_rank" in dims else None
    adapter = SimpleNamespace(
        header=header_info,
        X=las.X,
        xyz=xyz,
        return_number=return_number,
        number_of_returns=number_of_returns,
        red=np.asarray(las.red) if "red" in dims else None,
        green=np.asarray(las.green) if "green" in dims else None,
        blue=np.asarray(las.blue) if "blue" in dims else None,
        nir=np.asarray(las.nir) if "nir" in dims else None,
        intensity=intensity,
        scan_angle=scan_angle,
        scan_angle_rank=scan_angle_rank,
    )

    profile = profile_las_data(adapter)
    raw_dict = profile.to_dict()
    if profile.modality in C.MODALITIES:
        modality = profile.modality
    else:
        modality = (
            "airborne_lidar"
            if (profile.multi_return_available or profile.intensity_available)
            else "uav_photogrammetry"
        )
        logger.warning(
            "V3.3 profiler returned %r; mapped conservatively to %r (multi_return=%s, intensity=%s)",
            profile.modality,
            modality,
            profile.multi_return_available,
            profile.intensity_available,
        )
    return modality, raw_dict


def read_las(path: str) -> PipelineContext:
    """Read a LAS or LAZ file into a PipelineContext in metres without retaining laspy.

    Args:
        path: Path to an input ``.las`` or ``.laz`` file.

    Returns:
        ``PipelineContext`` populated with ``xyz`` of shape ``(N, 3)`` float64 in metres
        (scaled by ``xy_unit_factor`` / ``z_unit_factor`` from CRS), data-derived
        ``offset`` of shape ``(3,)`` float64 in metres, ``orig_class`` of shape ``(N,)``
        uint8, optional attributes (``rgb``, ``nir``, ``intensity``, ``return_number``,
        ``number_of_returns``), ``crs``, ``modality`` in ``C.MODALITIES``, zero-initialized
        ``labels`` of shape ``(N,)`` uint8, and created ``out_dir``.
    """
    import laspy

    logger.info("Reading LAS/LAZ file: %s", path)
    from sptin_v4.parallel import las_read
    las = las_read(path)
    xyz = np.column_stack(
        [np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]
    ).astype(np.float64)
    n = int(xyz.shape[0])
    if n == 0:
        raise ValueError(f"Input point cloud is empty: {path}")

    try:
        crs = las.header.parse_crs()
    except Exception as exc:
        logger.warning("Could not parse CRS from %s: %s", path, exc)
        crs = None

    xy_factor, z_factor = unit_factors(crs)
    xyz[:, :2] *= xy_factor
    xyz[:, 2] *= z_factor
    offset = xyz.min(axis=0).astype(np.float64)

    dims = set(las.point_format.dimension_names)
    rgb: np.ndarray | None = None
    if {"red", "green", "blue"}.issubset(dims):
        rgb = _scale_color_0_255(
            np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)])
        )
    nir = _scale_color_0_255(np.asarray(las.nir)) if "nir" in dims else None
    intensity = np.asarray(las.intensity).copy() if "intensity" in dims else None
    return_number = np.asarray(las.return_number).copy() if "return_number" in dims else None
    number_of_returns = (
        np.asarray(las.number_of_returns).copy() if "number_of_returns" in dims else None
    )
    orig_class = np.asarray(las.classification, dtype=np.uint8).copy()

    modality, modality_raw = _profile_modality_from_las(
        las=las,
        xyz=xyz,
        dims=dims,
        return_number=return_number,
        number_of_returns=number_of_returns,
        intensity=intensity,
        crs=crs,
    )

    stem = Path(path).stem
    out_dir = os.path.join(C.OUT_ROOT, stem)
    os.makedirs(out_dir, exist_ok=True)
    labels = np.zeros(n, dtype=np.uint8)

    # Release laspy handle before returning (writer re-reads input in Phase 8)
    del las

    ctx = PipelineContext(
        in_path=str(path),
        stem=stem,
        out_dir=out_dir,
        n=n,
        xyz=xyz,
        offset=offset,
        orig_class=orig_class,
        crs=crs,
        modality=modality,
        xy_unit_factor=xy_factor,
        z_unit_factor=z_factor,
        rgb=rgb,
        nir=nir,
        intensity=intensity,
        return_number=return_number,
        number_of_returns=number_of_returns,
        labels=labels,
        reports={
            "modality_raw": modality_raw,
            "xy_unit_factor": xy_factor,
            "z_unit_factor": z_factor,
        },
    )
    logger.info(
        "Loaded %s: n=%d modality=%s units=(%.6f, %.6f) crs=%s rgb=%s nir=%s",
        stem,
        n,
        modality,
        xy_factor,
        z_factor,
        "yes" if crs is not None else "no",
        rgb is not None,
        nir is not None,
    )
    from sptin_v4.data_check import enforce_aerial

    enforce_aerial(ctx)
    return ctx


def ctx_from_arrays(
    xyz: np.ndarray,
    stem: str,
    out_dir: str,
    intensity: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    return_number: np.ndarray | None = None,
    number_of_returns: np.ndarray | None = None,
    sensor: str = "auto",
) -> PipelineContext:
    """Build a PipelineContext from point arrays already in memory (the Windows viewer worker), in the
    given row order. ``xyz`` in metres; ``rgb`` uint8 0-255; ``sensor`` "auto", "airborne_lidar" or
    "uav_photogrammetry" (auto = V3.3 profiler on the arrays)."""
    from types import SimpleNamespace

    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    n = int(xyz.shape[0])
    if n == 0:
        raise ValueError("Input point cloud is empty")
    if sensor in C.MODALITIES:
        modality, raw = sensor, {"manual_override": sensor}
    else:
        profile_las_data, LASHeaderInfo = _import_v33_modality()
        mins = tuple(float(v) for v in xyz.min(axis=0))
        maxs = tuple(float(v) for v in xyz.max(axis=0))
        hdr = LASHeaderInfo(version_major=1, version_minor=2, point_format_id=2 if rgb is not None else 0,
                            point_record_length=26 if rgb is not None else 20, point_count=n,
                            scales=(0.001, 0.001, 0.001), offsets=mins, mins=mins, maxs=maxs,
                            has_rgb=rgb is not None, backend="arrays")
        adapter = SimpleNamespace(
            header=hdr, X=np.empty(n, np.int8), xyz=xyz,
            return_number=return_number, number_of_returns=number_of_returns,
            red=None if rgb is None else rgb[:, 0], green=None if rgb is None else rgb[:, 1],
            blue=None if rgb is None else rgb[:, 2], nir=None, intensity=intensity,
            scan_angle=None, scan_angle_rank=None)
        prof = profile_las_data(adapter)
        raw = prof.to_dict()
        if prof.modality in C.MODALITIES:
            modality = prof.modality
        else:
            modality = "airborne_lidar" if (prof.multi_return_available or prof.intensity_available) \
                else "uav_photogrammetry"
    os.makedirs(out_dir, exist_ok=True)
    ctx = PipelineContext(
        in_path="", stem=stem, out_dir=out_dir, n=n, xyz=xyz, offset=xyz.min(axis=0).astype(np.float64),
        orig_class=np.zeros(n, np.uint8), crs=None, modality=modality, rgb=rgb, nir=None,
        intensity=intensity, return_number=return_number, number_of_returns=number_of_returns,
        labels=np.zeros(n, np.uint8),
        reports={"modality_raw": raw, "xy_unit_factor": 1.0, "z_unit_factor": 1.0})
    logger.info("Loaded %s from arrays: n=%d modality=%s rgb=%s", stem, n, modality, rgb is not None)
    from sptin_v4.data_check import enforce_aerial

    enforce_aerial(ctx)
    return ctx
