"""Read-only LAS/LAZ input inspection and profile verification (Revision 3.1)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EXPECTED_PROFILE: dict[str, Any] = {
    "point_count": 579_034,
    "density_pts_per_m2": 10.28,
    "density_rel_tol": 0.15,
    "has_rgb": True,
    "has_intensity": True,
    "intensity_p99": 20_303.0,
    "intensity_p99_rel_tol": 0.15,
    "has_nir": False,
    "has_returns": True,
    "coordinate_units": "metres",
}


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_via_las_reader(las_path: Path) -> Any:
    """Load LAS file using sptinvisualizer.io.las_reader (with laspy fallback)."""
    try:
        from sptinvisualizer.io import las_reader  # type: ignore[import-not-found]

        for fn_name in ("read_las", "load_las", "read_las_file", "open_las"):
            fn = getattr(las_reader, fn_name, None)
            if callable(fn):
                return fn(las_path)
    except ImportError:
        pass

    try:
        import laspy
    except ImportError as exc:
        raise ImportError(
            "Neither sptinvisualizer.io.las_reader nor laspy is available to read LAS files."
        ) from exc

    return laspy.read(str(las_path))


def _extract_las_components(loaded: Any) -> dict[str, Any]:
    """Normalize loaded LAS object (custom dataclass, dict, or laspy.LasData)."""
    # Case 1: dict-like return from las_reader
    if isinstance(loaded, dict):
        if "las" in loaded and hasattr(loaded["las"], "header"):
            return _extract_from_laspy(loaded["las"])
        return loaded

    # Case 2: dataclass/wrapper holding a raw laspy object
    for attr in ("las", "raw_las", "las_data", "_las"):
        raw = getattr(loaded, attr, None)
        if raw is not None and hasattr(raw, "header"):
            return _extract_from_laspy(raw)

    # Case 3: direct laspy.LasData object
    if hasattr(loaded, "header") and hasattr(loaded, "point_format"):
        return _extract_from_laspy(loaded)

    # Case 4: structured dataclass with attributes (xyz, intensity, header, etc.)
    xyz = np.asarray(getattr(loaded, "xyz", np.empty((0, 3), dtype=np.float64)))
    return {
        "las_version": str(getattr(loaded, "las_version", "unknown")),
        "point_format_id": int(getattr(loaded, "point_format_id", -1)),
        "point_count": int(getattr(loaded, "point_count", len(xyz))),
        "scales": [float(v) for v in getattr(loaded, "scales", [1.0, 1.0, 1.0])],
        "offsets": [float(v) for v in getattr(loaded, "offsets", [0.0, 0.0, 0.0])],
        "xyz": xyz,
        "dimensions": list(getattr(loaded, "dimensions", [])),
        "extra_bytes": list(getattr(loaded, "extra_bytes", [])),
        "crs": getattr(loaded, "crs", None),
        "unit_metadata": getattr(loaded, "unit_metadata", "unknown"),
        "intensity": getattr(loaded, "intensity", None),
        "rgb": getattr(loaded, "rgb", None),
        "return_number": getattr(loaded, "return_number", None),
        "number_of_returns": getattr(loaded, "number_of_returns", None),
        "nir": getattr(loaded, "nir", None),
        "gps_time": getattr(loaded, "gps_time", None),
    }


def _extract_from_laspy(las: Any) -> dict[str, Any]:
    """Extract all required header and point fields from a laspy.LasData object."""
    header = las.header
    version = f"{header.version.major}.{header.version.minor}"
    pdrf_id = int(header.point_format.id)
    point_count = int(header.point_count)
    scales = [float(s) for s in header.scales]
    offsets = [float(o) for o in header.offsets]

    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    xyz = np.column_stack((x, y, z)) if point_count > 0 else np.empty((0, 3), dtype=np.float64)

    dim_names = list(las.point_format.dimension_names)
    extra_dims = []
    for dim in las.point_format.extra_dimensions:
        extra_dims.append(
            {
                "name": str(dim.name),
                "dtype": str(dim.dtype),
                "description": str(getattr(dim, "description", "")),
            }
        )

    crs_str: str | None = None
    unit_meta = "unknown"
    try:
        crs = header.parse_crs()
        if crs is not None:
            crs_str = crs.to_string() if hasattr(crs, "to_string") else str(crs)
            if hasattr(crs, "axis_info") and crs.axis_info:
                unit_meta = str(crs.axis_info[0].unit_name)
    except Exception:
        crs_str = None
        unit_meta = "unknown"

    rgb = None
    if all(c in dim_names for c in ("red", "green", "blue")):
        rgb = np.column_stack(
            (
                np.asarray(las.red),
                np.asarray(las.green),
                np.asarray(las.blue),
            )
        )

    intensity = np.asarray(las.intensity) if "intensity" in dim_names else None
    return_number = np.asarray(las.return_number) if "return_number" in dim_names else None
    num_returns = np.asarray(las.number_of_returns) if "number_of_returns" in dim_names else None
    nir = np.asarray(las.nir) if "nir" in dim_names else None
    gps_time = np.asarray(las.gps_time) if "gps_time" in dim_names else None

    return {
        "las_version": version,
        "point_format_id": pdrf_id,
        "point_count": point_count,
        "scales": scales,
        "offsets": offsets,
        "xyz": xyz,
        "dimensions": dim_names,
        "extra_bytes": extra_dims,
        "crs": crs_str,
        "unit_metadata": unit_meta,
        "intensity": intensity,
        "rgb": rgb,
        "return_number": return_number,
        "number_of_returns": num_returns,
        "nir": nir,
        "gps_time": gps_time,
    }


def _compare_profile(report: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Compare observed LAS inspection report against an expected profile."""
    matches: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []

    def _record(field: str, exp_val: Any, obs_val: Any, ok: bool, note: str = "") -> None:
        entry = {
            "field": field,
            "expected": exp_val,
            "observed": obs_val,
        }
        if note:
            entry["note"] = note
        if ok:
            matches.append(entry)
        else:
            differences.append(entry)

    if "point_count" in expected:
        obs = report["point_count"]
        exp = int(expected["point_count"])
        _record("point_count", exp, obs, obs == exp)

    if "density_pts_per_m2" in expected:
        obs = report["density_pts_per_m2"]
        exp = float(expected["density_pts_per_m2"])
        tol = float(expected.get("density_rel_tol", 0.15))
        ok = obs is not None and abs(obs - exp) <= tol * max(abs(exp), 1e-9)
        _record("density_pts_per_m2", exp, obs, ok, note=f"rel_tol={tol:.2f}")

    if "has_rgb" in expected:
        obs = bool(report["rgb"]["present"])
        exp = bool(expected["has_rgb"])
        _record("has_rgb", exp, obs, obs == exp)

    if "has_intensity" in expected:
        obs = bool(report["intensity"]["present"])
        exp = bool(expected["has_intensity"])
        _record("has_intensity", exp, obs, obs == exp)

    if "intensity_p99" in expected and report["intensity"]["present"]:
        obs = report["intensity"]["p99"]
        exp = float(expected["intensity_p99"])
        tol = float(expected.get("intensity_p99_rel_tol", 0.15))
        ok = obs is not None and abs(obs - exp) <= tol * max(abs(exp), 1e-9)
        _record("intensity_p99", exp, obs, ok, note=f"rel_tol={tol:.2f}")

    if "has_nir" in expected:
        obs = bool(report["nir"]["present"])
        exp = bool(expected["has_nir"])
        _record("has_nir", exp, obs, obs == exp)

    if "has_returns" in expected:
        obs = bool(report["returns"]["present"])
        exp = bool(expected["has_returns"])
        _record("has_returns", exp, obs, obs == exp)

    return {
        "matches": matches,
        "differences": differences,
        "all_matched": len(differences) == 0,
    }


def inspect_las_file(
    las_path: str | Path,
    expected_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a LAS/LAZ file read-only and compare against the Revision 3.1 profile.

    Checks LAS version, PDRF, point count, scales/offsets, XYZ bounds, CRS/unit
    metadata, RGB, intensity (including p99), return metadata, NIR presence,
    GPS time, Extra Bytes, and SHA-256. Reports explicit matches and differences
    against ``expected_profile`` (defaulting to the documented 579,034 pts /
    10.28 pts/m^2 / no NIR profile).
    """
    path = Path(las_path)
    if not path.is_file():
        raise FileNotFoundError(f"LAS file not found: {path}")

    profile = dict(DEFAULT_EXPECTED_PROFILE)
    if expected_profile is not None:
        profile.update(expected_profile)

    sha256 = compute_file_sha256(path)
    file_size_bytes = path.stat().st_size

    loaded = _load_via_las_reader(path)
    comp = _extract_las_components(loaded)

    xyz = np.asarray(comp["xyz"], dtype=np.float64)
    n_pts = int(comp["point_count"])

    if xyz.size > 0:
        mins = np.min(xyz, axis=0)
        maxs = np.max(xyz, axis=0)
        extents = maxs - mins
        area_m2 = float(extents[0] * extents[1])
        density = float(n_pts / area_m2) if area_m2 > 0.0 else None
        xyz_bounds = {
            "x_min": float(mins[0]),
            "x_max": float(maxs[0]),
            "y_min": float(mins[1]),
            "y_max": float(maxs[1]),
            "z_min": float(mins[2]),
            "z_max": float(maxs[2]),
            "extent_x": float(extents[0]),
            "extent_y": float(extents[1]),
            "extent_z": float(extents[2]),
            "bbox_area_m2": area_m2,
        }
    else:
        density = None
        xyz_bounds = {
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
            "z_min": None,
            "z_max": None,
            "extent_x": 0.0,
            "extent_y": 0.0,
            "extent_z": 0.0,
            "bbox_area_m2": 0.0,
        }

    # RGB summary
    rgb = comp["rgb"]
    if rgb is not None and len(rgb) > 0:
        rgb_arr = np.asarray(rgb)
        rgb_max = int(np.max(rgb_arr))
        rgb_info = {
            "present": True,
            "dtype": str(rgb_arr.dtype),
            "min": int(np.min(rgb_arr)),
            "max": rgb_max,
            "is_16bit_range": bool(rgb_max > 255),
            "nonzero_fraction": float(np.mean(np.any(rgb_arr > 0, axis=1))),
        }
    else:
        rgb_info = {"present": False}

    # Intensity summary
    intensity = comp["intensity"]
    if intensity is not None and len(intensity) > 0:
        int_arr = np.asarray(intensity, dtype=np.float64)
        intensity_info = {
            "present": True,
            "dtype": str(np.asarray(intensity).dtype),
            "min": float(np.min(int_arr)),
            "max": float(np.max(int_arr)),
            "median": float(np.median(int_arr)),
            "p99": float(np.percentile(int_arr, 99)),
        }
    else:
        intensity_info = {"present": False, "p99": None}

    # Return metadata summary
    rn = comp["return_number"]
    nr = comp["number_of_returns"]
    if rn is not None and nr is not None and len(rn) > 0:
        rn_arr = np.asarray(rn)
        nr_arr = np.asarray(nr)
        only_mask = (rn_arr == 1) & (nr_arr == 1)
        first_mask = (rn_arr == 1) & (nr_arr > 1)
        last_mask = (rn_arr == nr_arr) & (nr_arr > 1)
        inter_mask = (rn_arr > 1) & (rn_arr < nr_arr)
        invalid_mask = (rn_arr < 1) | (nr_arr < 1) | (rn_arr > nr_arr)
        returns_info = {
            "present": True,
            "max_return_number": int(np.max(rn_arr)),
            "max_number_of_returns": int(np.max(nr_arr)),
            "only_count": int(np.sum(only_mask)),
            "first_of_many_count": int(np.sum(first_mask)),
            "intermediate_count": int(np.sum(inter_mask)),
            "last_of_many_count": int(np.sum(last_mask)),
            "invalid_count": int(np.sum(invalid_mask)),
        }
    else:
        returns_info = {"present": False}

    # NIR summary
    nir = comp["nir"]
    if nir is not None and len(nir) > 0:
        nir_arr = np.asarray(nir)
        nir_info = {
            "present": True,
            "dtype": str(nir_arr.dtype),
            "min": float(np.min(nir_arr)),
            "max": float(np.max(nir_arr)),
            "nonzero_fraction": float(np.mean(nir_arr > 0)),
        }
    else:
        nir_info = {"present": False}

    # GPS time summary
    gps_time = comp["gps_time"]
    if gps_time is not None and len(gps_time) > 0:
        gps_arr = np.asarray(gps_time, dtype=np.float64)
        gps_info = {
            "present": True,
            "min": float(np.min(gps_arr)),
            "max": float(np.max(gps_arr)),
            "nonzero_fraction": float(np.mean(gps_arr != 0.0)),
        }
    else:
        gps_info = {"present": False}

    report: dict[str, Any] = {
        "file_path": str(path),
        "file_name": path.name,
        "file_size_bytes": int(file_size_bytes),
        "sha256": sha256,
        "las_version": comp["las_version"],
        "point_format_id": int(comp["point_format_id"]),
        "point_count": n_pts,
        "scales": comp["scales"],
        "offsets": comp["offsets"],
        "xyz_bounds": xyz_bounds,
        "density_pts_per_m2": density,
        "crs": comp["crs"],
        "unit_metadata": comp["unit_metadata"],
        "dimensions": comp["dimensions"],
        "rgb": rgb_info,
        "intensity": intensity_info,
        "returns": returns_info,
        "nir": nir_info,
        "gps_time": gps_info,
        "extra_bytes": comp["extra_bytes"],
        "expected_profile": profile,
    }
    report["profile_comparison"] = _compare_profile(report, profile)
    return report
