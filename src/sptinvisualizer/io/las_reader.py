"""LAS 1.2-1.4 reader supporting laspy with a pure-Python/NumPy binary fallback."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .point_index import PointIndex

try:
    import laspy  # type: ignore

    HAS_LASPY = True
except ImportError:  # pragma: no cover - sandbox fallback
    laspy = None
    HAS_LASPY = False


# ASPRS LAS 1.4 Extra Bytes data_type code -> NumPy little-endian dtype string
LAS_EXTRA_BYTE_DTYPE_MAP: dict[int, str] = {
    1: "<u1",
    2: "<i1",
    3: "<u2",
    4: "<i2",
    5: "<u4",
    6: "<i4",
    7: "<u8",
    8: "<i8",
    9: "<f4",
    10: "<f8",
}

PDRF_BASE_LENGTHS: dict[int, int] = {
    0: 20,
    1: 28,
    2: 26,
    3: 34,
    4: 57,
    5: 63,
    6: 30,
    7: 36,
    8: 38,
    9: 59,
    10: 67,
}

PDRF_WITH_GPS_TIME: frozenset[int] = frozenset({1, 3, 4, 5, 6, 7, 8, 9, 10})
PDRF_WITH_RGB: frozenset[int] = frozenset({2, 3, 5, 7, 8, 10})
PDRF_WITH_NIR: frozenset[int] = frozenset({8, 10})
PDRF_WITH_WAVEFORM: frozenset[int] = frozenset({4, 5, 9, 10})
LEGACY_PDRFS: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5})
EXTENDED_PDRFS: frozenset[int] = frozenset({6, 7, 8, 9, 10})


@dataclass
class LASHeaderInfo:
    """Normalized header metadata parsed from LAS 1.2-1.4 files."""

    version_major: int
    version_minor: int
    point_format_id: int
    point_record_length: int
    point_count: int
    scales: tuple[float, float, float]
    offsets: tuple[float, float, float]
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]
    global_encoding: int = 0
    file_source_id: int = 0
    system_identifier: str = ""
    generating_software: str = ""
    creation_day_of_year: int = 0
    creation_year: int = 0
    header_size: int = 375
    offset_to_point_data: int = 375
    vlr_count: int = 0
    evlr_count: int = 0
    is_compressed: bool = False
    has_gps_time: bool = False
    has_rgb: bool = False
    has_nir: bool = False
    has_waveform: bool = False
    extra_byte_dims: dict[str, dict[str, Any]] = field(default_factory=dict)
    crs_wkt: str | None = None
    backend: str = "numpy_fallback"

    @property
    def version_str(self) -> str:
        return f"{self.version_major}.{self.version_minor}"

    @property
    def is_extended_pdrf(self) -> bool:
        return self.point_format_id in EXTENDED_PDRFS


@dataclass
class LASData:
    """In-memory LAS point cloud preserving exact integer XYZ and all source fields."""

    header: LASHeaderInfo
    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    intensity: np.ndarray
    return_number: np.ndarray
    number_of_returns: np.ndarray
    scan_direction_flag: np.ndarray
    edge_of_flight_line: np.ndarray
    classification: np.ndarray
    synthetic: np.ndarray
    key_point: np.ndarray
    withheld: np.ndarray
    overlap: np.ndarray
    scanner_channel: np.ndarray
    scan_angle_rank: np.ndarray | None
    scan_angle: np.ndarray | None
    user_data: np.ndarray
    point_source_id: np.ndarray
    gps_time: np.ndarray | None = None
    red: np.ndarray | None = None
    green: np.ndarray | None = None
    blue: np.ndarray | None = None
    nir: np.ndarray | None = None
    waveform_bytes: np.ndarray | None = None
    extra_bytes: dict[str, np.ndarray] = field(default_factory=dict)
    extra_byte_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_legacy_classification_byte: np.ndarray | None = None
    raw_legacy_return_byte: np.ndarray | None = None
    point_index: PointIndex = field(init=False)
    source_path: str | None = None

    def __post_init__(self) -> None:
        self.point_index = PointIndex.from_count(int(self.X.shape[0]))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.X.astype(np.float64) * self.header.scales[0] + self.header.offsets[0]

    @property
    def y(self) -> np.ndarray:
        return self.Y.astype(np.float64) * self.header.scales[1] + self.header.offsets[1]

    @property
    def z(self) -> np.ndarray:
        return self.Z.astype(np.float64) * self.header.scales[2] + self.header.offsets[2]

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack((self.x, self.y, self.z))


def _decode_ascii(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def _parse_extra_bytes_vlr(payload: bytes) -> dict[str, dict[str, Any]]:
    """Parse ASPRS LAS 1.4 Extra Bytes VLR (User ID 'LASF_Spec', Record ID 4)."""
    dims: dict[str, dict[str, Any]] = {}
    record_size = 192
    n_records = len(payload) // record_size
    for i in range(n_records):
        rec = payload[i * record_size : (i + 1) * record_size]
        data_type = rec[2]
        options = rec[3]
        name = _decode_ascii(rec[4:36])
        description = _decode_ascii(rec[160:192])
        if data_type not in LAS_EXTRA_BYTE_DTYPE_MAP:
            continue
        dtype_str = LAS_EXTRA_BYTE_DTYPE_MAP[data_type]
        dims[name] = {
            "name": name,
            "data_type": int(data_type),
            "dtype": dtype_str,
            "options": int(options),
            "description": description,
            "itemsize": np.dtype(dtype_str).itemsize,
        }
    return dims


def _parse_header_binary(path: Path) -> tuple[LASHeaderInfo, list[tuple[str, int, bytes]]]:
    """Pure-Python binary parser for LAS 1.2-1.4 public header and VLRs."""
    with path.open("rb") as f:
        base_hdr = f.read(227)
        if len(base_hdr) < 227:
            raise ValueError(f"File too small to be a valid LAS file: {path}")
        if base_hdr[0:4] != b"LASF":
            raise ValueError(f"Invalid LAS signature {base_hdr[0:4]!r} in {path}")

        file_source_id, global_encoding = struct.unpack_from("<HH", base_hdr, 4)
        version_major, version_minor = struct.unpack_from("<BB", base_hdr, 24)
        system_identifier = _decode_ascii(base_hdr[26:58])
        generating_software = _decode_ascii(base_hdr[58:90])
        creation_doy, creation_year = struct.unpack_from("<HH", base_hdr, 90)
        header_size, offset_to_point_data, vlr_count = struct.unpack_from("<HII", base_hdr, 94)
        raw_pdrf, point_record_length = struct.unpack_from("<BH", base_hdr, 104)

        is_compressed = bool(raw_pdrf & 0x80) or bool(raw_pdrf & 0x40)
        point_format_id = int(raw_pdrf & 0x3F)
        legacy_point_count = struct.unpack_from("<I", base_hdr, 107)[0]
        sx, sy, sz = struct.unpack_from("<ddd", base_hdr, 131)
        ox, oy, oz = struct.unpack_from("<ddd", base_hdr, 155)
        max_x, min_x, max_y, min_y, max_z, min_z = struct.unpack_from("<dddddd", base_hdr, 179)

        evlr_count = 0
        point_count = int(legacy_point_count)
        if version_major == 1 and version_minor >= 4 and header_size >= 375:
            ext_hdr = f.read(header_size - 227)
            if len(ext_hdr) >= 148:
                evlr_count = struct.unpack_from("<I", ext_hdr, 16)[0]
                ext_point_count = struct.unpack_from("<Q", ext_hdr, 20)[0]
                if ext_point_count > 0 or legacy_point_count == 0:
                    point_count = int(ext_point_count)
        elif header_size > 227:
            f.seek(header_size)

        vlrs: list[tuple[str, int, bytes]] = []
        extra_byte_dims: dict[str, dict[str, Any]] = {}
        crs_wkt: str | None = None
        f.seek(header_size)
        for _ in range(vlr_count):
            vlr_hdr = f.read(54)
            if len(vlr_hdr) < 54:
                break
            _reserved, user_id_raw, record_id, rec_len = struct.unpack_from("<H16sHH", vlr_hdr, 0)
            user_id = _decode_ascii(user_id_raw)
            payload = f.read(rec_len)
            vlrs.append((user_id, int(record_id), payload))
            if user_id == "LASF_Spec" and record_id == 4:
                extra_byte_dims.update(_parse_extra_bytes_vlr(payload))
            elif user_id == "LASF_Projection" and record_id in (2111, 2112):
                crs_wkt = _decode_ascii(payload)

    info = LASHeaderInfo(
        version_major=int(version_major),
        version_minor=int(version_minor),
        point_format_id=point_format_id,
        point_record_length=int(point_record_length),
        point_count=point_count,
        scales=(float(sx), float(sy), float(sz)),
        offsets=(float(ox), float(oy), float(oz)),
        mins=(float(min_x), float(min_y), float(min_z)),
        maxs=(float(max_x), float(max_y), float(max_z)),
        global_encoding=int(global_encoding),
        file_source_id=int(file_source_id),
        system_identifier=system_identifier,
        generating_software=generating_software,
        creation_day_of_year=int(creation_doy),
        creation_year=int(creation_year),
        header_size=int(header_size),
        offset_to_point_data=int(offset_to_point_data),
        vlr_count=int(vlr_count),
        evlr_count=int(evlr_count),
        is_compressed=is_compressed,
        has_gps_time=point_format_id in PDRF_WITH_GPS_TIME,
        has_rgb=point_format_id in PDRF_WITH_RGB,
        has_nir=point_format_id in PDRF_WITH_NIR,
        has_waveform=point_format_id in PDRF_WITH_WAVEFORM,
        extra_byte_dims=extra_byte_dims,
        crs_wkt=crs_wkt,
        backend="numpy_fallback",
    )
    return info, vlrs


def _build_point_dtype(header: LASHeaderInfo) -> np.dtype:
    """Build structured NumPy dtype matching a LAS 1.2-1.4 point record layout."""
    pdrf = header.point_format_id
    if pdrf not in PDRF_BASE_LENGTHS:
        raise ValueError(f"Unsupported LAS Point Data Record Format: {pdrf}")

    fields: list[tuple[str, str] | tuple[str, str, tuple[int, ...]]] = [
        ("X", "<i4"),
        ("Y", "<i4"),
        ("Z", "<i4"),
        ("intensity", "<u2"),
    ]
    if pdrf in LEGACY_PDRFS:
        fields.extend(
            [
                ("return_byte", "<u1"),
                ("classification_byte", "<u1"),
                ("scan_angle_rank", "<i1"),
                ("user_data", "<u1"),
                ("point_source_id", "<u2"),
            ]
        )
        if pdrf in (1, 3, 4, 5):
            fields.append(("gps_time", "<f8"))
        if pdrf in (2, 3, 5):
            fields.extend([("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
        if pdrf in (4, 5):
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
        if pdrf in (7, 8, 10):
            fields.extend([("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
        if pdrf in (8, 10):
            fields.append(("nir", "<u2"))
        if pdrf in (9, 10):
            fields.append(("waveform_bytes", "V29"))

    consumed = PDRF_BASE_LENGTHS[pdrf]
    for name, spec in header.extra_byte_dims.items():
        if consumed + spec["itemsize"] <= header.point_record_length:
            fields.append((f"eb__{name}", spec["dtype"]))
            consumed += spec["itemsize"]

    if consumed < header.point_record_length:
        fields.append(("_trailing_pad", f"V{header.point_record_length - consumed}"))

    return np.dtype(fields)


def _read_las_numpy_fallback(path: Path) -> LASData:
    """Read an uncompressed LAS 1.2-1.4 file using pure Python + NumPy."""
    header, _ = _parse_header_binary(path)
    if header.is_compressed or path.suffix.lower() == ".laz":
        raise RuntimeError(
            f"Cannot read LAZ compressed file {path} with numpy_fallback; install laspy + lazrs."
        )

    dt = _build_point_dtype(header)
    if dt.itemsize != header.point_record_length:
        raise ValueError(
            f"Constructed dtype size {dt.itemsize} != header point_record_length "
            f"{header.point_record_length} for PDRF {header.point_format_id}."
        )

    with path.open("rb") as f:
        f.seek(header.offset_to_point_data)
        raw = np.fromfile(f, dtype=dt, count=header.point_count)

    if raw.shape[0] != header.point_count:
        raise ValueError(
            f"Truncated LAS file {path}: expected {header.point_count} points, read {raw.shape[0]}."
        )

    pdrf = header.point_format_id
    if pdrf in LEGACY_PDRFS:
        ret_b = raw["return_byte"].copy()
        cls_b = raw["classification_byte"].copy()
        return_number = (ret_b & 0x07).astype(np.uint8)
        number_of_returns = ((ret_b >> 3) & 0x07).astype(np.uint8)
        scan_direction_flag = ((ret_b >> 6) & 0x01).astype(np.uint8)
        edge_of_flight_line = ((ret_b >> 7) & 0x01).astype(np.uint8)

        classification = (cls_b & 0x1F).astype(np.uint8)
        synthetic = ((cls_b >> 5) & 0x01).astype(np.uint8)
        key_point = ((cls_b >> 6) & 0x01).astype(np.uint8)
        withheld = ((cls_b >> 7) & 0x01).astype(np.uint8)
        overlap = np.zeros(header.point_count, dtype=np.uint8)
        scanner_channel = np.zeros(header.point_count, dtype=np.uint8)
        scan_angle_rank = raw["scan_angle_rank"].copy()
        scan_angle = None
        raw_legacy_cls = cls_b
        raw_legacy_ret = ret_b
    else:
        ret_b = raw["return_byte"]
        flg_b = raw["flags_byte"]
        return_number = (ret_b & 0x0F).astype(np.uint8)
        number_of_returns = ((ret_b >> 4) & 0x0F).astype(np.uint8)
        synthetic = (flg_b & 0x01).astype(np.uint8)
        key_point = ((flg_b >> 1) & 0x01).astype(np.uint8)
        withheld = ((flg_b >> 2) & 0x01).astype(np.uint8)
        overlap = ((flg_b >> 3) & 0x01).astype(np.uint8)
        scanner_channel = ((flg_b >> 4) & 0x03).astype(np.uint8)
        scan_direction_flag = ((flg_b >> 6) & 0x01).astype(np.uint8)
        edge_of_flight_line = ((flg_b >> 7) & 0x01).astype(np.uint8)

        classification = raw["classification"].copy()
        scan_angle_rank = None
        scan_angle = raw["scan_angle"].copy()
        raw_legacy_cls = None
        raw_legacy_ret = None

    extra_bytes: dict[str, np.ndarray] = {}
    for name in header.extra_byte_dims:
        field_key = f"eb__{name}"
        if field_key in raw.dtype.names:
            extra_bytes[name] = raw[field_key].copy()

    return LASData(
        header=header,
        X=raw["X"].copy(),
        Y=raw["Y"].copy(),
        Z=raw["Z"].copy(),
        intensity=raw["intensity"].copy(),
        return_number=return_number,
        number_of_returns=number_of_returns,
        scan_direction_flag=scan_direction_flag,
        edge_of_flight_line=edge_of_flight_line,
        classification=classification,
        synthetic=synthetic,
        key_point=key_point,
        withheld=withheld,
        overlap=overlap,
        scanner_channel=scanner_channel,
        scan_angle_rank=scan_angle_rank,
        scan_angle=scan_angle,
        user_data=raw["user_data"].copy(),
        point_source_id=raw["point_source_id"].copy(),
        gps_time=raw["gps_time"].copy() if "gps_time" in raw.dtype.names else None,
        red=raw["red"].copy() if "red" in raw.dtype.names else None,
        green=raw["green"].copy() if "green" in raw.dtype.names else None,
        blue=raw["blue"].copy() if "blue" in raw.dtype.names else None,
        nir=raw["nir"].copy() if "nir" in raw.dtype.names else None,
        waveform_bytes=(
            raw["waveform_bytes"].copy() if "waveform_bytes" in raw.dtype.names else None
        ),
        extra_bytes=extra_bytes,
        extra_byte_specs=dict(header.extra_byte_dims),
        raw_legacy_classification_byte=raw_legacy_cls,
        raw_legacy_return_byte=raw_legacy_ret,
        source_path=str(path),
    )


def _read_las_laspy(path: Path) -> LASData:
    """Read a LAS/LAZ file via laspy into the normalized LASData container."""
    las = laspy.read(str(path))
    hdr = las.header
    pdrf = int(hdr.point_format.id)
    n = int(len(las.points))

    extra_specs: dict[str, dict[str, Any]] = {}
    extra_bytes: dict[str, np.ndarray] = {}
    for dim in hdr.point_format.extra_dimensions:
        arr = np.asarray(las[dim.name]).copy()
        extra_bytes[dim.name] = arr
        extra_specs[dim.name] = {
            "name": dim.name,
            "dtype": str(arr.dtype),
            "description": getattr(dim, "description", ""),
            "itemsize": arr.dtype.itemsize,
        }

    crs_wkt: str | None = None
    try:
        crs = hdr.parse_crs()
        if crs is not None:
            crs_wkt = crs.to_wkt()
    except Exception:
        crs_wkt = None

    info = LASHeaderInfo(
        version_major=int(hdr.version.major),
        version_minor=int(hdr.version.minor),
        point_format_id=pdrf,
        point_record_length=int(hdr.point_format.size),
        point_count=n,
        scales=(float(hdr.scales[0]), float(hdr.scales[1]), float(hdr.scales[2])),
        offsets=(float(hdr.offsets[0]), float(hdr.offsets[1]), float(hdr.offsets[2])),
        mins=(float(hdr.mins[0]), float(hdr.mins[1]), float(hdr.mins[2])),
        maxs=(float(hdr.maxs[0]), float(hdr.maxs[1]), float(hdr.maxs[2])),
        global_encoding=int(hdr.global_encoding.value),
        file_source_id=int(hdr.file_source_id),
        system_identifier=str(hdr.system_identifier),
        generating_software=str(hdr.generating_software),
        header_size=int(getattr(hdr, 'header_size', 375 if (hdr.version.major, hdr.version.minor) >= (1, 4) else (235 if (hdr.version.major, hdr.version.minor) >= (1, 3) else 227))),
        offset_to_point_data=int(hdr.offset_to_point_data),
        vlr_count=len(hdr.vlrs or []),
        evlr_count=len(getattr(hdr, "evlrs", None) or []),
        is_compressed=path.suffix.lower() == ".laz",
        has_gps_time=pdrf in PDRF_WITH_GPS_TIME,
        has_rgb=pdrf in PDRF_WITH_RGB,
        has_nir=pdrf in PDRF_WITH_NIR,
        has_waveform=pdrf in PDRF_WITH_WAVEFORM,
        extra_byte_dims=extra_specs,
        crs_wkt=crs_wkt,
        backend="laspy",
    )

    dim_names = set(hdr.point_format.dimension_names)
    classification = np.asarray(las.classification, dtype=np.uint8).copy()
    synthetic = (
        np.asarray(las.synthetic, dtype=np.uint8).copy()
        if "synthetic" in dim_names
        else np.zeros(n, dtype=np.uint8)
    )
    key_point = (
        np.asarray(las.key_point, dtype=np.uint8).copy()
        if "key_point" in dim_names
        else np.zeros(n, dtype=np.uint8)
    )
    withheld = (
        np.asarray(las.withheld, dtype=np.uint8).copy()
        if "withheld" in dim_names
        else np.zeros(n, dtype=np.uint8)
    )
    overlap = (
        np.asarray(las.overlap, dtype=np.uint8).copy()
        if "overlap" in dim_names
        else np.zeros(n, dtype=np.uint8)
    )
    scanner_channel = (
        np.asarray(las.scanner_channel, dtype=np.uint8).copy()
        if "scanner_channel" in dim_names
        else np.zeros(n, dtype=np.uint8)
    )

    raw_legacy_cls = None
    raw_legacy_ret = None
    if pdrf in LEGACY_PDRFS:
        raw_legacy_cls = (
            (classification & 0x1F)
            | ((synthetic & 0x01) << 5)
            | ((key_point & 0x01) << 6)
            | ((withheld & 0x01) << 7)
        ).astype(np.uint8)
        ret_num = np.asarray(las.return_number, dtype=np.uint8)
        num_ret = np.asarray(las.number_of_returns, dtype=np.uint8)
        sdir = np.asarray(las.scan_direction_flag, dtype=np.uint8)
        eofl = np.asarray(las.edge_of_flight_line, dtype=np.uint8)
        raw_legacy_ret = (
            (ret_num & 0x07)
            | ((num_ret & 0x07) << 3)
            | ((sdir & 0x01) << 6)
            | ((eofl & 0x01) << 7)
        ).astype(np.uint8)

    return LASData(
        header=info,
        X=np.asarray(las.X, dtype=np.int32).copy(),
        Y=np.asarray(las.Y, dtype=np.int32).copy(),
        Z=np.asarray(las.Z, dtype=np.int32).copy(),
        intensity=np.asarray(las.intensity, dtype=np.uint16).copy(),
        return_number=np.asarray(las.return_number, dtype=np.uint8).copy(),
        number_of_returns=np.asarray(las.number_of_returns, dtype=np.uint8).copy(),
        scan_direction_flag=np.asarray(las.scan_direction_flag, dtype=np.uint8).copy(),
        edge_of_flight_line=np.asarray(las.edge_of_flight_line, dtype=np.uint8).copy(),
        classification=classification,
        synthetic=synthetic,
        key_point=key_point,
        withheld=withheld,
        overlap=overlap,
        scanner_channel=scanner_channel,
        scan_angle_rank=(
            np.asarray(las.scan_angle_rank, dtype=np.int8).copy()
            if "scan_angle_rank" in dim_names
            else None
        ),
        scan_angle=(
            np.asarray(las.scan_angle, dtype=np.int16).copy()
            if "scan_angle" in dim_names
            else None
        ),
        user_data=np.asarray(las.user_data, dtype=np.uint8).copy(),
        point_source_id=np.asarray(las.point_source_id, dtype=np.uint16).copy(),
        gps_time=(
            np.asarray(las.gps_time, dtype=np.float64).copy()
            if "gps_time" in dim_names
            else None
        ),
        red=np.asarray(las.red, dtype=np.uint16).copy() if "red" in dim_names else None,
        green=np.asarray(las.green, dtype=np.uint16).copy() if "green" in dim_names else None,
        blue=np.asarray(las.blue, dtype=np.uint16).copy() if "blue" in dim_names else None,
        nir=np.asarray(las.nir, dtype=np.uint16).copy() if "nir" in dim_names else None,
        extra_bytes=extra_bytes,
        extra_byte_specs=extra_specs,
        raw_legacy_classification_byte=raw_legacy_cls,
        raw_legacy_return_byte=raw_legacy_ret,
        source_path=str(path),
    )


def read_las_header(path: str | Path, backend: str = "auto") -> LASHeaderInfo:
    """Read LAS 1.2-1.4 header metadata without loading all point records."""
    las_path = Path(path)
    if not las_path.is_file():
        raise FileNotFoundError(f"LAS file not found: {las_path}")
    if backend == "laspy" or (backend == "auto" and HAS_LASPY and las_path.suffix.lower() == ".laz"):
        if not HAS_LASPY:
            raise RuntimeError("laspy backend requested but laspy is not installed.")
        with laspy.open(str(las_path)) as reader:
            hdr = reader.header
            pdrf = int(hdr.point_format.id)
            extra_specs = {
                dim.name: {
                    "name": dim.name,
                    "dtype": str(dim.dtype),
                    "description": getattr(dim, "description", ""),
                    "itemsize": np.dtype(dim.dtype).itemsize,
                }
                for dim in hdr.point_format.extra_dimensions
            }
            return LASHeaderInfo(
                version_major=int(hdr.version.major),
                version_minor=int(hdr.version.minor),
                point_format_id=pdrf,
                point_record_length=int(hdr.point_format.size),
                point_count=int(hdr.point_count),
                scales=(float(hdr.scales[0]), float(hdr.scales[1]), float(hdr.scales[2])),
                offsets=(float(hdr.offsets[0]), float(hdr.offsets[1]), float(hdr.offsets[2])),
                mins=(float(hdr.mins[0]), float(hdr.mins[1]), float(hdr.mins[2])),
                maxs=(float(hdr.maxs[0]), float(hdr.maxs[1]), float(hdr.maxs[2])),
                global_encoding=int(hdr.global_encoding.value),
                file_source_id=int(hdr.file_source_id),
                system_identifier=str(hdr.system_identifier),
                generating_software=str(hdr.generating_software),
                header_size=int(getattr(hdr, 'header_size', 375 if (hdr.version.major, hdr.version.minor) >= (1, 4) else (235 if (hdr.version.major, hdr.version.minor) >= (1, 3) else 227))),
                offset_to_point_data=int(hdr.offset_to_point_data),
                vlr_count=len(hdr.vlrs or []),
                evlr_count=len(getattr(hdr, "evlrs", None) or []),
                is_compressed=las_path.suffix.lower() == ".laz",
                has_gps_time=pdrf in PDRF_WITH_GPS_TIME,
                has_rgb=pdrf in PDRF_WITH_RGB,
                has_nir=pdrf in PDRF_WITH_NIR,
                has_waveform=pdrf in PDRF_WITH_WAVEFORM,
                extra_byte_dims=extra_specs,
                backend="laspy",
            )
    info, _ = _parse_header_binary(las_path)
    return info


def read_las(path: str | Path, backend: str = "auto") -> LASData:
    """Read a LAS/LAZ file using laspy when available or the NumPy LAS 1.2-1.4 fallback."""
    las_path = Path(path)
    if not las_path.is_file():
        raise FileNotFoundError(f"LAS file not found: {las_path}")
    if backend not in {"auto", "laspy", "numpy_fallback"}:
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'laspy', or 'numpy_fallback'.")

    if backend == "laspy" or (backend == "auto" and HAS_LASPY):
        if not HAS_LASPY:
            raise RuntimeError("laspy backend requested but laspy is not installed.")
        return _read_las_laspy(las_path)
    return _read_las_numpy_fallback(las_path)
