"""Post-export point preservation, PDRF migration verification, and SHA-256 utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config.classes import ALLOWED_ASPRS_CODES
from .las_reader import EXTENDED_PDRFS, LEGACY_PDRFS, LASData, read_las
from .las_writer import (
    convert_scan_angle_rank_to_extended,
    migrate_legacy_classification_byte,
    migrate_legacy_return_byte,
)


@dataclass
class PreservationReport:
    """Structured result of verifying point preservation between input and reopened output LAS."""

    passed: bool
    checks: dict[str, bool]
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "details": dict(self.details),
            "errors": list(self.errors),
        }


@dataclass
class MigrationVerificationReport:
    """Structured result of verifying legacy-to-extended PDRF bit-level migration."""

    passed: bool
    source_pdrf: int
    target_pdrf: int
    checks: dict[str, bool]
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "source_pdrf": self.source_pdrf,
            "target_pdrf": self.target_pdrf,
            "checks": dict(self.checks),
            "details": dict(self.details),
            "errors": list(self.errors),
        }


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without loading it all into RAM."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ensure_las_data(obj: LASData | str | Path, backend: str = "auto") -> LASData:
    if isinstance(obj, LASData):
        return obj
    return read_las(obj, backend=backend)


def verify_point_preservation(
    input_las: LASData | str | Path,
    output_las: LASData | str | Path,
    check_classification_allowed: bool = False,
    required_extra_bytes: Sequence[str] | None = None,
    backend: str = "auto",
) -> PreservationReport:
    """Verify exact point preservation between original source LAS and reopened output LAS.

    Checks:
      - Point count & exact 0..N-1 ordering
      - Header scales and offsets
      - Exact int32 X, Y, Z coordinates
      - Intensity, return_number, number_of_returns, scan_direction_flag, edge_of_flight_line
      - RGB (if present in source), NIR (if present in source)
      - user_data, point_source_id
      - Existing source Extra Bytes (unless explicitly overwritten)
      - Required Revision 3.1 Extra Bytes presence (if specified)
      - Optional check that classification codes lie within Revision 3.1 ASPRS set
    """
    inp = _ensure_las_data(input_las, backend=backend)
    out = _ensure_las_data(output_las, backend=backend)

    checks: dict[str, bool] = {}
    errors: list[str] = []

    def _record(name: str, ok: bool, msg: str = "") -> None:
        checks[name] = bool(ok)
        if not ok and msg:
            errors.append(msg)

    _record(
        "point_count_equal",
        len(inp) == len(out),
        f"Point count mismatch: input={len(inp)}, output={len(out)}",
    )
    _record(
        "scales_equal",
        inp.header.scales == out.header.scales,
        f"Header scales mismatch: input={inp.header.scales}, output={out.header.scales}",
    )
    _record(
        "offsets_equal",
        inp.header.offsets == out.header.offsets,
        f"Header offsets mismatch: input={inp.header.offsets}, output={out.header.offsets}",
    )

    if len(inp) == len(out):
        _record("X_exact", bool(np.array_equal(inp.X, out.X)), "Integer X coordinates differ.")
        _record("Y_exact", bool(np.array_equal(inp.Y, out.Y)), "Integer Y coordinates differ.")
        _record("Z_exact", bool(np.array_equal(inp.Z, out.Z)), "Integer Z coordinates differ.")
        _record(
            "intensity_exact",
            bool(np.array_equal(inp.intensity, out.intensity)),
            "Intensity values differ.",
        )
        _record(
            "return_number_exact",
            bool(np.array_equal(inp.return_number, out.return_number)),
            "return_number values differ.",
        )
        _record(
            "number_of_returns_exact",
            bool(np.array_equal(inp.number_of_returns, out.number_of_returns)),
            "number_of_returns values differ.",
        )
        _record(
            "scan_direction_flag_exact",
            bool(np.array_equal(inp.scan_direction_flag, out.scan_direction_flag)),
            "scan_direction_flag values differ.",
        )
        _record(
            "edge_of_flight_line_exact",
            bool(np.array_equal(inp.edge_of_flight_line, out.edge_of_flight_line)),
            "edge_of_flight_line values differ.",
        )
        _record(
            "user_data_exact",
            bool(np.array_equal(inp.user_data, out.user_data)),
            "user_data values differ.",
        )
        _record(
            "point_source_id_exact",
            bool(np.array_equal(inp.point_source_id, out.point_source_id)),
            "point_source_id values differ.",
        )

        if inp.red is not None:
            rgb_ok = (
                out.red is not None
                and out.green is not None
                and out.blue is not None
                and np.array_equal(inp.red, out.red)
                and np.array_equal(inp.green, out.green)
                and np.array_equal(inp.blue, out.blue)
            )
            _record("rgb_exact", rgb_ok, "RGB channels were not preserved exactly.")

        if inp.nir is not None:
            nir_ok = out.nir is not None and np.array_equal(inp.nir, out.nir)
            _record("nir_exact", nir_ok, "NIR channel was not preserved exactly.")

        # Existing source Extra Bytes preservation
        if inp.extra_bytes:
            all_eb_ok = True
            for name, src_arr in inp.extra_bytes.items():
                if name not in out.extra_bytes or not np.array_equal(src_arr, out.extra_bytes[name]):
                    all_eb_ok = False
                    errors.append(f"Existing Extra Byte {name!r} not preserved exactly.")
            checks["existing_extra_bytes_exact"] = all_eb_ok

        if required_extra_bytes:
            missing = [name for name in required_extra_bytes if name not in out.extra_bytes]
            _record(
                "required_extra_bytes_present",
                len(missing) == 0,
                f"Missing required Extra Bytes in output: {missing}",
            )

        if check_classification_allowed:
            unique_codes = {int(c) for c in np.unique(out.classification)}
            disallowed = sorted(unique_codes - ALLOWED_ASPRS_CODES)
            _record(
                "classification_codes_allowed",
                len(disallowed) == 0,
                f"Output contains non-approved ASPRS classification codes: {disallowed}",
            )

    passed = all(checks.values()) and len(errors) == 0
    return PreservationReport(
        passed=passed,
        checks=checks,
        details={
            "input_point_count": len(inp),
            "output_point_count": len(out),
            "input_pdrf": inp.header.point_format_id,
            "output_pdrf": out.header.point_format_id,
            "output_version": out.header.version_str,
            "output_extra_bytes": sorted(out.extra_bytes.keys()),
        },
        errors=errors,
    )


def verify_pdrf_migration(
    input_las: LASData | str | Path,
    output_las: LASData | str | Path,
    gps_time_synthesized: bool = False,
    expect_classification_preserved: bool = False,
    backend: str = "auto",
) -> MigrationVerificationReport:
    """Verify bit-level Revision 3.1 PDRF migration rules from legacy (0-5) to extended (6-10)."""
    inp = _ensure_las_data(input_las, backend=backend)
    out = _ensure_las_data(output_las, backend=backend)

    src_pdrf = inp.header.point_format_id
    dst_pdrf = out.header.point_format_id
    checks: dict[str, bool] = {}
    errors: list[str] = []

    def _record(name: str, ok: bool, msg: str = "") -> None:
        checks[name] = bool(ok)
        if not ok and msg:
            errors.append(msg)

    _record(
        "point_count_equal",
        len(inp) == len(out),
        f"Point count mismatch: {len(inp)} != {len(out)}",
    )

    if len(inp) == len(out) and src_pdrf in LEGACY_PDRFS and dst_pdrf in EXTENDED_PDRFS:
        raw_cls = inp.raw_legacy_classification_byte
        if raw_cls is None:
            raw_cls = (
                (inp.classification & 0x1F)
                | ((inp.synthetic & 0x01) << 5)
                | ((inp.key_point & 0x01) << 6)
                | ((inp.withheld & 0x01) << 7)
            ).astype(np.uint8)
        expected_cls = migrate_legacy_classification_byte(raw_cls)

        raw_ret = inp.raw_legacy_return_byte
        if raw_ret is None:
            raw_ret = (
                (inp.return_number & 0x07)
                | ((inp.number_of_returns & 0x07) << 3)
                | ((inp.scan_direction_flag & 0x01) << 6)
                | ((inp.edge_of_flight_line & 0x01) << 7)
            ).astype(np.uint8)
        expected_ret = migrate_legacy_return_byte(raw_ret)

        _record(
            "no_extended_class_12",
            not bool(np.any(out.classification == 12)),
            "Found forbidden extended class 12 in LAS 1.4 output.",
        )
        _record(
            "synthetic_flag_migrated",
            bool(np.array_equal(out.synthetic, expected_cls.synthetic)),
            "Synthetic flag mismatch after migration.",
        )
        _record(
            "key_point_flag_migrated",
            bool(np.array_equal(out.key_point, expected_cls.key_point)),
            "Key-point flag mismatch after migration.",
        )
        _record(
            "withheld_flag_migrated",
            bool(np.array_equal(out.withheld, expected_cls.withheld)),
            "Withheld flag mismatch after migration.",
        )
        _record(
            "overlap_flag_migrated",
            bool(np.array_equal(out.overlap, expected_cls.overlap)),
            "Legacy class 12 -> overlap flag bit 3 mismatch.",
        )
        if expect_classification_preserved:
            _record(
                "classification_migrated",
                bool(np.array_equal(out.classification, expected_cls.classification)),
                "Migrated classification array mismatch.",
            )
        _record(
            "return_number_migrated",
            bool(np.array_equal(out.return_number, expected_ret.return_number)),
            "Return number mismatch after migration.",
        )
        _record(
            "number_of_returns_migrated",
            bool(np.array_equal(out.number_of_returns, expected_ret.number_of_returns)),
            "Number of returns mismatch after migration.",
        )
        _record(
            "scan_direction_flag_migrated",
            bool(np.array_equal(out.scan_direction_flag, expected_ret.scan_direction_flag)),
            "Scan direction flag bit 6 mismatch after migration.",
        )
        _record(
            "edge_of_flight_line_migrated",
            bool(np.array_equal(out.edge_of_flight_line, expected_ret.edge_of_flight_line)),
            "Edge of flight line bit 7 mismatch after migration.",
        )
        _record(
            "scanner_channel_zero_initialized",
            bool(np.all(out.scanner_channel == 0)),
            "scanner_channel was not initialized to 0 during legacy->extended migration.",
        )

        if inp.scan_angle_rank is not None and out.scan_angle is not None:
            expected_angle = convert_scan_angle_rank_to_extended(inp.scan_angle_rank)
            _record(
                "scan_angle_converted",
                bool(np.array_equal(out.scan_angle, expected_angle)),
                "Scan angle int8->int16 (0.006 deg) conversion mismatch.",
            )

        if inp.gps_time is not None:
            gps_ok = out.gps_time is not None and bool(
                np.array_equal(inp.gps_time, out.gps_time)
            )
            _record("gps_time_preserved", gps_ok, "Existing gps_time was not preserved.")
        else:
            gps_ok = (
                gps_time_synthesized
                and out.gps_time is not None
                and bool(np.all(out.gps_time == 0.0))
            )
            _record(
                "gps_time_synthesized_zero",
                gps_ok,
                "Expected synthesized 0.0 gps_time with gps_time_synthesized=True for PDRF 0/2.",
            )

    passed = all(checks.values()) and len(errors) == 0
    return MigrationVerificationReport(
        passed=passed,
        source_pdrf=src_pdrf,
        target_pdrf=dst_pdrf,
        checks=checks,
        details={
            "gps_time_synthesized": gps_time_synthesized,
            "output_version": out.header.version_str,
        },
        errors=errors,
    )
