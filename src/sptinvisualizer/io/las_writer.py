"""Revision 3.1 two-profile LAS 1.4 writer with explicit bit-level PDRF migration."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config.classes import EXTRA_BYTES_SPECS, ExtraByteSpec
from .las_reader import (
    EXTENDED_PDRFS,
    HAS_LASPY,
    LEGACY_PDRFS,
    PDRF_BASE_LENGTHS,
    PDRF_WITH_WAVEFORM,
    LASData,
    laspy,
)

# Profile A target PDRF mapping for legacy -> LAS 1.4 Extended
LEGACY_TO_EXTENDED_PDRF: dict[int, int] = {
    0: 6,
    1: 6,
    2: 7,
    3: 7,
    4: 9,
    5: 10,
}

# Reverse map from NumPy dtype string to ASPRS LAS 1.4 Extra Bytes data_type code
DTYPE_TO_LAS_EXTRA_TYPE: dict[str, int] = {
    "u1": 1,
    "uint8": 1,
    "<u1": 1,
    "i1": 2,
    "int8": 2,
    "<i1": 2,
    "u2": 3,
    "uint16": 3,
    "<u2": 3,
    "i2": 4,
    "int16": 4,
    "<i2": 4,
    "u4": 5,
    "uint32": 5,
    "<u4": 5,
    "i4": 6,
    "int32": 6,
    "<i4": 6,
    "u8": 7,
    "uint64": 7,
    "<u8": 7,
    "i8": 8,
    "int64": 8,
    "<i8": 8,
    "f4": 9,
    "float32": 9,
    "<f4": 9,
    "f8": 10,
    "float64": 10,
    "<f8": 10,
}


class WaveformPreservationError(RuntimeError):
    """Raised when a waveform PDRF (4 or 5) cannot be losslessly migrated to 9 or 10."""


@dataclass(frozen=True)
class MigratedClassificationFlags:
    """Result of migrating a legacy LAS 1.2/1.3 classification byte to LAS 1.4."""

    classification: np.ndarray
    synthetic: np.ndarray
    key_point: np.ndarray
    withheld: np.ndarray
    overlap: np.ndarray
    legacy_overlap_count: int


@dataclass(frozen=True)
class MigratedReturnFlags:
    """Result of migrating a legacy 3-bit return/direction/edge byte to LAS 1.4."""

    return_number: np.ndarray
    number_of_returns: np.ndarray
    scan_direction_flag: np.ndarray
    edge_of_flight_line: np.ndarray
    packed_return_byte: np.ndarray


@dataclass
class ExportReport:
    """Summary metadata emitted by write_las()."""

    output_path: str
    profile: str
    backend: str
    source_pdrf: int
    target_pdrf: int
    target_version: str
    point_count: int
    gps_time_synthesized: bool
    legacy_overlap_migrated_count: int
    scanner_channel_initialized: bool
    added_extra_bytes: list[str] = field(default_factory=list)
    preserved_extra_bytes: list[str] = field(default_factory=list)


def migrate_legacy_classification_byte(
    raw_classification_byte: np.ndarray,
    overlap_replacement_class: int = 1,
) -> MigratedClassificationFlags:
    """Migrate legacy LAS 1.2/1.3 classification byte (PDRF 0-5) to LAS 1.4 fields.

    Extracts:
      - bits 0-4 -> base classification (0..31)
      - bit 5    -> synthetic flag (0/1)
      - bit 6    -> key-point flag (0/1)
      - bit 7    -> withheld flag (0/1)
    Migrates legacy class 12 (Overlap Points) to LAS 1.4 overlap flag (bit 3 of
    flags_byte) and replaces those points' classification with overlap_replacement_class
    (default 1 = Unclassified) so ZERO points are written as extended class 12.
    """
    if overlap_replacement_class == 12 or not (0 <= overlap_replacement_class <= 255):
        raise ValueError(
            f"overlap_replacement_class must be in 0..255 and != 12, got {overlap_replacement_class}."
        )
    raw = np.asarray(raw_classification_byte, dtype=np.uint8)
    base_cls = (raw & 0x1F).astype(np.uint8)
    synthetic = ((raw >> 5) & 0x01).astype(np.uint8)
    key_point = ((raw >> 6) & 0x01).astype(np.uint8)
    withheld = ((raw >> 7) & 0x01).astype(np.uint8)

    overlap_mask = base_cls == 12
    overlap = overlap_mask.astype(np.uint8)
    legacy_overlap_count = int(overlap_mask.sum())

    migrated_cls = base_cls.copy()
    if legacy_overlap_count > 0:
        migrated_cls[overlap_mask] = np.uint8(overlap_replacement_class)

    assert not np.any(migrated_cls == 12), "Extended LAS 1.4 output must never write class 12."
    return MigratedClassificationFlags(
        classification=migrated_cls,
        synthetic=synthetic,
        key_point=key_point,
        withheld=withheld,
        overlap=overlap,
        legacy_overlap_count=legacy_overlap_count,
    )


def migrate_legacy_return_byte(raw_return_byte: np.ndarray) -> MigratedReturnFlags:
    """Migrate legacy LAS 1.2/1.3 return byte (PDRF 0-5) to LAS 1.4 extended layout.

    Extracts:
      - bits 0-2 -> 3-bit Return Number -> 4-bit low nibble of LAS 1.4 return_byte
      - bits 3-5 -> 3-bit Number of Returns -> 4-bit high nibble of LAS 1.4 return_byte
      - bit 6    -> Scan Direction Flag -> preserved at bit 6 of LAS 1.4 flags_byte
      - bit 7    -> Edge of Flight Line -> preserved at bit 7 of LAS 1.4 flags_byte
    """
    raw = np.asarray(raw_return_byte, dtype=np.uint8)
    return_number = (raw & 0x07).astype(np.uint8)
    number_of_returns = ((raw >> 3) & 0x07).astype(np.uint8)
    scan_direction_flag = ((raw >> 6) & 0x01).astype(np.uint8)
    edge_of_flight_line = ((raw >> 7) & 0x01).astype(np.uint8)
    packed_return_byte = (
        (return_number & 0x0F) | ((number_of_returns & 0x0F) << 4)
    ).astype(np.uint8)
    return MigratedReturnFlags(
        return_number=return_number,
        number_of_returns=number_of_returns,
        scan_direction_flag=scan_direction_flag,
        edge_of_flight_line=edge_of_flight_line,
        packed_return_byte=packed_return_byte,
    )


def convert_scan_angle_rank_to_extended(scan_angle_rank: np.ndarray) -> np.ndarray:
    """Convert legacy int8 scan_angle_rank (1-deg) to LAS 1.4 int16 scan_angle (0.006-deg)."""
    rank = np.asarray(scan_angle_rank, dtype=np.float64)
    extended = np.rint(rank / 0.006)
    extended = np.clip(extended, -30000.0, 30000.0)
    return extended.astype(np.int16)


def pack_extended_flags_byte(
    synthetic: np.ndarray,
    key_point: np.ndarray,
    withheld: np.ndarray,
    overlap: np.ndarray,
    scanner_channel: np.ndarray,
    scan_direction_flag: np.ndarray,
    edge_of_flight_line: np.ndarray,
) -> np.ndarray:
    """Pack LAS 1.4 PDRF 6-10 classification/scanner/direction/edge flags byte."""
    return (
        (np.asarray(synthetic, dtype=np.uint8) & 0x01)
        | ((np.asarray(key_point, dtype=np.uint8) & 0x01) << 1)
        | ((np.asarray(withheld, dtype=np.uint8) & 0x01) << 2)
        | ((np.asarray(overlap, dtype=np.uint8) & 0x01) << 3)
        | ((np.asarray(scanner_channel, dtype=np.uint8) & 0x03) << 4)
        | ((np.asarray(scan_direction_flag, dtype=np.uint8) & 0x01) << 6)
        | ((np.asarray(edge_of_flight_line, dtype=np.uint8) & 0x01) << 7)
    ).astype(np.uint8)


def _encode_extra_bytes_vlr(specs: list[dict[str, Any]]) -> bytes:
    """Build an ASPRS LAS 1.4 Extra Bytes VLR payload (192 bytes per dimension)."""
    chunks: list[bytes] = []
    for spec in specs:
        data_type = int(spec["data_type"])
        name_b = spec["name"].encode("ascii")[:32].ljust(32, b"\x00")
        desc_b = spec.get("description", "").encode("ascii")[:32].ljust(32, b"\x00")
        rec = bytearray(192)
        rec[2] = data_type
        rec[3] = 0  # options
        rec[4:36] = name_b
        rec[160:192] = desc_b
        chunks.append(bytes(rec))
    return b"".join(chunks)


def _merge_extra_bytes(
    source: LASData,
    new_extra_bytes: dict[str, np.ndarray] | None,
    preserve_existing_extra_bytes: bool,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[str], list[str]]:
    """Combine preserved source Extra Bytes and Revision 3.1 Extra Bytes without duplicates."""
    n = len(source)
    merged: dict[str, np.ndarray] = {}
    specs: list[dict[str, Any]] = []
    preserved_names: list[str] = []
    added_names: list[str] = []

    spec_lookup: dict[str, ExtraByteSpec] = {s.name: s for s in EXTRA_BYTES_SPECS}

    if preserve_existing_extra_bytes:
        for name, arr in source.extra_bytes.items():
            if new_extra_bytes is not None and name in new_extra_bytes:
                continue  # Updated in place without duplicating dimension
            arr_np = np.asarray(arr)
            if arr_np.shape[0] != n:
                raise ValueError(f"Preserved extra byte {name!r} length mismatch: {arr_np.shape[0]} != {n}.")
            dtype_str = str(arr_np.dtype)
            if dtype_str not in DTYPE_TO_LAS_EXTRA_TYPE:
                raise ValueError(f"Unsupported extra byte dtype {dtype_str!r} for {name!r}.")
            merged[name] = arr_np
            preserved_names.append(name)
            desc = source.extra_byte_specs.get(name, {}).get("description", "")
            specs.append(
                {
                    "name": name,
                    "data_type": DTYPE_TO_LAS_EXTRA_TYPE[dtype_str],
                    "dtype": "<" + np.dtype(dtype_str).str[1:],
                    "description": desc,
                }
            )

    if new_extra_bytes:
        for name, arr in new_extra_bytes.items():
            if name in spec_lookup:
                eb_spec = spec_lookup[name]
                arr_np = np.asarray(arr, dtype=eb_spec.dtype)
                data_type = eb_spec.las_data_type
                desc = eb_spec.description
            else:
                arr_np = np.asarray(arr)
                dtype_str = str(arr_np.dtype)
                if dtype_str not in DTYPE_TO_LAS_EXTRA_TYPE:
                    raise ValueError(f"Unsupported extra byte dtype {dtype_str!r} for {name!r}.")
                data_type = DTYPE_TO_LAS_EXTRA_TYPE[dtype_str]
                desc = ""
            if arr_np.shape[0] != n:
                raise ValueError(f"Extra byte {name!r} length mismatch: {arr_np.shape[0]} != {n}.")
            merged[name] = arr_np
            added_names.append(name)
            specs.append(
                {
                    "name": name,
                    "data_type": data_type,
                    "dtype": "<" + arr_np.dtype.str[1:],
                    "description": desc,
                }
            )

    return merged, specs, preserved_names, added_names


def _write_las_numpy_fallback(
    output_path: Path,
    source: LASData,
    target_version: tuple[int, int],
    target_pdrf: int,
    classification: np.ndarray,
    synthetic: np.ndarray,
    key_point: np.ndarray,
    withheld: np.ndarray,
    overlap: np.ndarray,
    scanner_channel: np.ndarray,
    return_number: np.ndarray,
    number_of_returns: np.ndarray,
    scan_direction_flag: np.ndarray,
    edge_of_flight_line: np.ndarray,
    scan_angle_rank: np.ndarray | None,
    scan_angle: np.ndarray | None,
    gps_time: np.ndarray | None,
    merged_extra: dict[str, np.ndarray],
    extra_specs: list[dict[str, Any]],
) -> None:
    """Write a compliant LAS 1.2-1.4 file using pure Python + NumPy."""
    n = len(source)
    v_maj, v_min = target_version
    header_size = 375 if (v_maj == 1 and v_min >= 4) else (235 if v_min == 3 else 227)

    vlrs: list[tuple[str, int, bytes, str]] = []
    if extra_specs:
        vlrs.append(("LASF_Spec", 4, _encode_extra_bytes_vlr(extra_specs), "Extra Bytes"))
    if source.header.crs_wkt:
        wkt_bytes = source.header.crs_wkt.encode("utf-8") + b"\x00"
        vlrs.append(("LASF_Projection", 2112, wkt_bytes, "OGC WKT CRS"))

    vlr_total_bytes = sum(54 + len(payload) for _, _, payload, _ in vlrs)
    offset_to_point_data = header_size + vlr_total_bytes

    fields: list[tuple[str, str]] = [
        ("X", "<i4"),
        ("Y", "<i4"),
        ("Z", "<i4"),
        ("intensity", "<u2"),
    ]
    if target_pdrf in LEGACY_PDRFS:
        fields.extend(
            [
                ("return_byte", "<u1"),
                ("classification_byte", "<u1"),
                ("scan_angle_rank", "<i1"),
                ("user_data", "<u1"),
                ("point_source_id", "<u2"),
            ]
        )
        if target_pdrf in (1, 3, 4, 5):
            fields.append(("gps_time", "<f8"))
        if target_pdrf in (2, 3, 5):
            fields.extend([("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
        if target_pdrf in (4, 5):
            fields.append(("waveform_bytes", "V29"))
    else:
        fields.extend(
            [
                ("return_byte", "<u1"),
                ("flags_byte", "<u1"),
                ("classification", "<u1"),
                ("user_data", "<u1"),
                ("scan_angle", "<i2"),
                ("point_source_id", "<u2"),
                ("gps_time", "<f8"),
            ]
        )
        if target_pdrf in (7, 8, 10):
            fields.extend([("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
        if target_pdrf in (8, 10):
            fields.append(("nir", "<u2"))
        if target_pdrf in (9, 10):
            fields.append(("waveform_bytes", "V29"))

    for spec in extra_specs:
        fields.append((f"eb__{spec['name']}", spec["dtype"]))

    pt_dtype = np.dtype(fields)
    pt_len = pt_dtype.itemsize
    records = np.zeros(n, dtype=pt_dtype)
    records["X"] = source.X
    records["Y"] = source.Y
    records["Z"] = source.Z
    records["intensity"] = source.intensity
    records["user_data"] = source.user_data
    records["point_source_id"] = source.point_source_id

    if target_pdrf in LEGACY_PDRFS:
        records["return_byte"] = (
            (return_number & 0x07)
            | ((number_of_returns & 0x07) << 3)
            | ((scan_direction_flag & 0x01) << 6)
            | ((edge_of_flight_line & 0x01) << 7)
        ).astype(np.uint8)
        records["classification_byte"] = (
            (classification & 0x1F)
            | ((synthetic & 0x01) << 5)
            | ((key_point & 0x01) << 6)
            | ((withheld & 0x01) << 7)
        ).astype(np.uint8)
        records["scan_angle_rank"] = (
            scan_angle_rank if scan_angle_rank is not None else np.zeros(n, dtype=np.int8)
        )
    else:
        records["return_byte"] = (
            (return_number & 0x0F) | ((number_of_returns & 0x0F) << 4)
        ).astype(np.uint8)
        records["flags_byte"] = pack_extended_flags_byte(
            synthetic=synthetic,
            key_point=key_point,
            withheld=withheld,
            overlap=overlap,
            scanner_channel=scanner_channel,
            scan_direction_flag=scan_direction_flag,
            edge_of_flight_line=edge_of_flight_line,
        )
        records["classification"] = classification.astype(np.uint8)
        records["scan_angle"] = (
            scan_angle if scan_angle is not None else np.zeros(n, dtype=np.int16)
        )

    if "gps_time" in records.dtype.names:
        records["gps_time"] = (
            gps_time if gps_time is not None else np.zeros(n, dtype=np.float64)
        )
    if "red" in records.dtype.names:
        records["red"] = source.red if source.red is not None else np.zeros(n, dtype=np.uint16)
        records["green"] = (
            source.green if source.green is not None else np.zeros(n, dtype=np.uint16)
        )
        records["blue"] = source.blue if source.blue is not None else np.zeros(n, dtype=np.uint16)
    if "nir" in records.dtype.names:
        records["nir"] = source.nir if source.nir is not None else np.zeros(n, dtype=np.uint16)
    if "waveform_bytes" in records.dtype.names and source.waveform_bytes is not None:
        records["waveform_bytes"] = source.waveform_bytes

    for spec in extra_specs:
        records[f"eb__{spec['name']}"] = merged_extra[spec["name"]]

    # Compute exact scaled min/max bounds
    if n > 0:
        xs, ys, zs = source.x, source.y, source.z
        min_x, max_x = float(xs.min()), float(xs.max())
        min_y, max_y = float(ys.min()), float(ys.max())
        min_z, max_z = float(zs.min()), float(zs.max())
    else:
        min_x = max_x = min_y = max_y = min_z = max_z = 0.0

    # Points by return histograms
    ret_counts_15 = [int(np.sum(return_number == r)) for r in range(1, 16)]
    ret_counts_5 = [c if c <= 0xFFFFFFFF else 0 for c in ret_counts_15[:5]]
    legacy_pt_count = n if (v_min < 4 or target_pdrf in LEGACY_PDRFS) and n <= 0xFFFFFFFF else 0

    hdr = bytearray(header_size)
    hdr[0:4] = b"LASF"
    struct.pack_into("<HH", hdr, 4, source.header.file_source_id, source.header.global_encoding)
    struct.pack_into("<BB", hdr, 24, v_maj, v_min)
    hdr[26:58] = source.header.system_identifier.encode("ascii", errors="replace")[:32].ljust(
        32, b"\x00"
    )
    hdr[58:90] = b"SPTinVisualizer_v8".ljust(32, b"\x00")
    struct.pack_into(
        "<HH", hdr, 90, source.header.creation_day_of_year, source.header.creation_year
    )
    struct.pack_into("<HII", hdr, 94, header_size, offset_to_point_data, len(vlrs))
    struct.pack_into("<BH", hdr, 104, target_pdrf, pt_len)
    struct.pack_into("<I", hdr, 107, legacy_pt_count)
    struct.pack_into("<5I", hdr, 111, *ret_counts_5)
    struct.pack_into("<ddd", hdr, 131, *source.header.scales)
    struct.pack_into("<ddd", hdr, 155, *source.header.offsets)
    struct.pack_into("<dddddd", hdr, 179, max_x, min_x, max_y, min_y, max_z, min_z)

    if v_maj == 1 and v_min >= 4:
        struct.pack_into("<Q", hdr, 247, n)
        struct.pack_into("<15Q", hdr, 255, *ret_counts_15)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(hdr)
        for user_id, rec_id, payload, desc in vlrs:
            vlr_hdr = struct.pack(
                "<H16sHH32s",
                0,
                user_id.encode("ascii")[:16].ljust(16, b"\x00"),
                rec_id,
                len(payload),
                desc.encode("ascii")[:32].ljust(32, b"\x00"),
            )
            f.write(vlr_hdr)
            f.write(payload)
        records.tofile(f)


def _write_las_laspy(
    output_path: Path,
    source: LASData,
    target_version: tuple[int, int],
    target_pdrf: int,
    classification: np.ndarray,
    synthetic: np.ndarray,
    key_point: np.ndarray,
    withheld: np.ndarray,
    overlap: np.ndarray,
    scanner_channel: np.ndarray,
    return_number: np.ndarray,
    number_of_returns: np.ndarray,
    scan_direction_flag: np.ndarray,
    edge_of_flight_line: np.ndarray,
    scan_angle_rank: np.ndarray | None,
    scan_angle: np.ndarray | None,
    gps_time: np.ndarray | None,
    merged_extra: dict[str, np.ndarray],
    extra_specs: list[dict[str, Any]],
) -> None:
    """Write a LAS/LAZ file via laspy preserving exact integer coordinates and fields."""
    header = laspy.LasHeader(
        point_format=target_pdrf,
        version=f"{target_version[0]}.{target_version[1]}",
    )
    header.scales = np.array(source.header.scales, dtype=np.float64)
    header.offsets = np.array(source.header.offsets, dtype=np.float64)
    header.file_source_id = source.header.file_source_id
    header.generating_software = "SPTinVisualizer_v8"

    for spec in extra_specs:
        header.add_extra_dim(
            laspy.ExtraBytesParams(
                name=spec["name"],
                type=np.dtype(spec["dtype"]),
                description=spec.get("description", ""),
            )
        )

    las = laspy.LasData(header)
    las.X = source.X
    las.Y = source.Y
    las.Z = source.Z
    las.intensity = source.intensity
    las.return_number = return_number
    las.number_of_returns = number_of_returns
    las.scan_direction_flag = scan_direction_flag
    las.edge_of_flight_line = edge_of_flight_line
    las.classification = classification
    las.synthetic = synthetic
    las.key_point = key_point
    las.withheld = withheld
    las.user_data = source.user_data
    las.point_source_id = source.point_source_id

    if target_pdrf in EXTENDED_PDRFS:
        las.overlap = overlap
        las.scanner_channel = scanner_channel
        if scan_angle is not None:
            las.scan_angle = scan_angle
    else:
        if scan_angle_rank is not None:
            las.scan_angle_rank = scan_angle_rank

    if target_pdrf in {1, 3, 4, 5, 6, 7, 8, 9, 10} and gps_time is not None:
        las.gps_time = gps_time
    if target_pdrf in {2, 3, 5, 7, 8, 10} and source.red is not None:
        las.red = source.red
        las.green = source.green
        las.blue = source.blue
    if target_pdrf in {8, 10} and source.nir is not None:
        las.nir = source.nir

    for spec in extra_specs:
        las[spec["name"]] = merged_extra[spec["name"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(output_path))


def write_las(
    output_path: str | Path,
    source: LASData,
    classification: np.ndarray | None = None,
    extra_bytes: dict[str, np.ndarray] | None = None,
    profile: str = "profile_a_extended_1_4",
    preserve_existing_extra_bytes: bool = True,
    strict_waveform_guard: bool = True,
    backend: str = "auto",
) -> ExportReport:
    """Write a Revision 3.1 point-preserving LAS/LAZ file using Profile A or Profile B.

    Profile A ('profile_a_extended_1_4'):
      Migrates legacy PDRF 0-5 to LAS 1.4 Extended PDRF 6/7/9/10 with explicit
      bit-level classification, return, direction, edge, scan-angle, scanner_channel,
      and gps_time migration, and raises WaveformPreservationError if PDRF 4/5
      waveform records cannot be losslessly preserved.

    Profile B ('profile_b_legacy'):
      Zero-conversion legacy preservation keeping original LAS version and PDRF.
      Refuses classification codes > 31 that cannot be represented in legacy 5-bit fields.
    """
    if profile not in {"profile_a_extended_1_4", "profile_b_legacy"}:
        raise ValueError(
            f"Unknown export profile {profile!r}; expected 'profile_a_extended_1_4' or 'profile_b_legacy'."
        )
    if backend not in {"auto", "laspy", "numpy_fallback"}:
        raise ValueError(f"Unknown backend {backend!r}.")

    out_path = Path(output_path)
    n = len(source)
    src_pdrf = source.header.point_format_id

    use_laspy = backend == "laspy" or (backend == "auto" and HAS_LASPY)
    if backend == "laspy" and not HAS_LASPY:
        raise RuntimeError("laspy backend requested but laspy is not installed.")
    if out_path.suffix.lower() == ".laz" and not use_laspy:
        raise RuntimeError("Writing .laz requires laspy + lazrs.")

    gps_time_synthesized = False
    legacy_overlap_count = 0
    scanner_channel_initialized = False

    if profile == "profile_a_extended_1_4":
        target_version = (1, 4)
        if src_pdrf in LEGACY_PDRFS:
            target_pdrf = LEGACY_TO_EXTENDED_PDRF[src_pdrf]
            if src_pdrf in PDRF_WITH_WAVEFORM and strict_waveform_guard:
                # Waveform PDRF 4/5 -> 9/10 requires lossless EVLR/waveform packet migration.
                # Neither raw point-copy without waveform packet EVLRs nor standard laspy
                # conversion guarantees lossless waveform packet preservation.
                raise WaveformPreservationError(
                    f"Source PDRF {src_pdrf} contains waveform metadata that cannot be "
                    f"losslessly migrated to PDRF {target_pdrf} without verified waveform "
                    "packet EVLR preservation. Aborting conversion to prevent silent waveform loss."
                )

            # Bit-level classification migration from raw legacy byte
            raw_cls_byte = source.raw_legacy_classification_byte
            if raw_cls_byte is None:
                raw_cls_byte = (
                    (source.classification & 0x1F)
                    | ((source.synthetic & 0x01) << 5)
                    | ((source.key_point & 0x01) << 6)
                    | ((source.withheld & 0x01) << 7)
                ).astype(np.uint8)
            migrated_cls = migrate_legacy_classification_byte(raw_cls_byte)
            legacy_overlap_count = migrated_cls.legacy_overlap_count

            # Bit-level return/direction/edge migration
            raw_ret_byte = source.raw_legacy_return_byte
            if raw_ret_byte is None:
                raw_ret_byte = (
                    (source.return_number & 0x07)
                    | ((source.number_of_returns & 0x07) << 3)
                    | ((source.scan_direction_flag & 0x01) << 6)
                    | ((source.edge_of_flight_line & 0x01) << 7)
                ).astype(np.uint8)
            migrated_ret = migrate_legacy_return_byte(raw_ret_byte)

            final_cls = (
                migrated_cls.classification
                if classification is None
                else np.asarray(classification, dtype=np.uint8)
            )
            if np.any(final_cls == 12):
                raise ValueError(
                    "Extended LAS 1.4 export forbids writing class 12 (Overlap); use overlap flag bit 3."
                )
            synthetic = migrated_cls.synthetic
            key_point = migrated_cls.key_point
            withheld = migrated_cls.withheld
            overlap = migrated_cls.overlap
            scanner_channel = np.zeros(n, dtype=np.uint8)
            scanner_channel_initialized = True
            return_number = migrated_ret.return_number
            number_of_returns = migrated_ret.number_of_returns
            scan_direction_flag = migrated_ret.scan_direction_flag
            edge_of_flight_line = migrated_ret.edge_of_flight_line

            if source.scan_angle_rank is not None:
                scan_angle = convert_scan_angle_rank_to_extended(source.scan_angle_rank)
            else:
                scan_angle = np.zeros(n, dtype=np.int16)
            scan_angle_rank = None

            if source.gps_time is not None:
                gps_time = source.gps_time.copy()
                gps_time_synthesized = False
            else:
                gps_time = np.zeros(n, dtype=np.float64)
                gps_time_synthesized = True
        else:
            # Already Extended PDRF 6-10: preserve format as-is
            target_pdrf = src_pdrf
            final_cls = (
                source.classification.copy()
                if classification is None
                else np.asarray(classification, dtype=np.uint8)
            )
            if np.any(final_cls == 12):
                raise ValueError(
                    "Extended LAS 1.4 export forbids writing class 12 (Overlap); use overlap flag bit 3."
                )
            synthetic = source.synthetic.copy()
            key_point = source.key_point.copy()
            withheld = source.withheld.copy()
            overlap = source.overlap.copy()
            scanner_channel = source.scanner_channel.copy()
            return_number = source.return_number.copy()
            number_of_returns = source.number_of_returns.copy()
            scan_direction_flag = source.scan_direction_flag.copy()
            edge_of_flight_line = source.edge_of_flight_line.copy()
            scan_angle = (
                source.scan_angle.copy()
                if source.scan_angle is not None
                else np.zeros(n, dtype=np.int16)
            )
            scan_angle_rank = None
            gps_time = (
                source.gps_time.copy()
                if source.gps_time is not None
                else np.zeros(n, dtype=np.float64)
            )
    else:
        # Profile B: Zero-Conversion Legacy Preservation
        target_version = (source.header.version_major, source.header.version_minor)
        target_pdrf = src_pdrf
        final_cls = (
            source.classification.copy()
            if classification is None
            else np.asarray(classification, dtype=np.uint8)
        )
        if target_pdrf in LEGACY_PDRFS and np.any(final_cls > 31):
            bad_codes = sorted(int(c) for c in np.unique(final_cls[final_cls > 31]))
            raise ValueError(
                f"Profile B legacy PDRF {target_pdrf} only supports 5-bit classification (0..31); "
                f"found codes {bad_codes}. Use Profile A ('profile_a_extended_1_4') for LAS 1.4 codes."
            )
        synthetic = source.synthetic.copy()
        key_point = source.key_point.copy()
        withheld = source.withheld.copy()
        overlap = source.overlap.copy()
        scanner_channel = source.scanner_channel.copy()
        return_number = source.return_number.copy()
        number_of_returns = source.number_of_returns.copy()
        scan_direction_flag = source.scan_direction_flag.copy()
        edge_of_flight_line = source.edge_of_flight_line.copy()
        scan_angle_rank = (
            source.scan_angle_rank.copy() if source.scan_angle_rank is not None else None
        )
        scan_angle = source.scan_angle.copy() if source.scan_angle is not None else None
        gps_time = source.gps_time.copy() if source.gps_time is not None else None

    if final_cls.shape[0] != n:
        raise ValueError(f"classification length ({final_cls.shape[0]}) != source point count ({n}).")

    merged_extra, extra_specs, preserved_names, added_names = _merge_extra_bytes(
        source=source,
        new_extra_bytes=extra_bytes,
        preserve_existing_extra_bytes=preserve_existing_extra_bytes,
    )

    writer_fn = _write_las_laspy if use_laspy else _write_las_numpy_fallback
    writer_fn(
        output_path=out_path,
        source=source,
        target_version=target_version,
        target_pdrf=target_pdrf,
        classification=final_cls,
        synthetic=synthetic,
        key_point=key_point,
        withheld=withheld,
        overlap=overlap,
        scanner_channel=scanner_channel,
        return_number=return_number,
        number_of_returns=number_of_returns,
        scan_direction_flag=scan_direction_flag,
        edge_of_flight_line=edge_of_flight_line,
        scan_angle_rank=scan_angle_rank,
        scan_angle=scan_angle,
        gps_time=gps_time,
        merged_extra=merged_extra,
        extra_specs=extra_specs,
    )

    return ExportReport(
        output_path=str(out_path),
        profile=profile,
        backend="laspy" if use_laspy else "numpy_fallback",
        source_pdrf=src_pdrf,
        target_pdrf=target_pdrf,
        target_version=f"{target_version[0]}.{target_version[1]}",
        point_count=n,
        gps_time_synthesized=gps_time_synthesized,
        legacy_overlap_migrated_count=legacy_overlap_count,
        scanner_channel_initialized=scanner_channel_initialized,
        added_extra_bytes=added_names,
        preserved_extra_bytes=preserved_names,
    )
