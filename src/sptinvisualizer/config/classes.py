"""ASPRS LAS 1.4 classification ontology, enums, and CloudCompare-safe Extra Bytes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag


class ASPRSClass(IntEnum):
    """Approved Revision 3.1 ASPRS LAS 1.4 classification codes."""

    UNCLASSIFIED = 1
    GROUND = 2
    LOW_VEGETATION = 3
    MEDIUM_VEGETATION = 4
    HIGH_VEGETATION = 5
    BUILDING = 6
    WATER = 9
    ROAD_SURFACE = 11
    WIRE_GUARD = 13
    WIRE_CONDUCTOR = 14
    TRANSMISSION_TOWER = 15
    WIRE_STRUCTURE_CONNECTOR = 16
    UTILITY_LIGHT_POLE = 64


ALLOWED_ASPRS_CODES: frozenset[int] = frozenset(int(c) for c in ASPRSClass)

ASPRS_CLASS_NAMES: dict[int, str] = {
    ASPRSClass.UNCLASSIFIED: "Unclassified",
    ASPRSClass.GROUND: "Ground",
    ASPRSClass.LOW_VEGETATION: "Low vegetation",
    ASPRSClass.MEDIUM_VEGETATION: "Medium vegetation",
    ASPRSClass.HIGH_VEGETATION: "High vegetation",
    ASPRSClass.BUILDING: "Building",
    ASPRSClass.WATER: "Water",
    ASPRSClass.ROAD_SURFACE: "Road surface",
    ASPRSClass.WIRE_GUARD: "Wire guard",
    ASPRSClass.WIRE_CONDUCTOR: "Wire conductor",
    ASPRSClass.TRANSMISSION_TOWER: "Transmission tower",
    ASPRSClass.WIRE_STRUCTURE_CONNECTOR: "Wire-structure connector",
    ASPRSClass.UTILITY_LIGHT_POLE: "Utility/light pole (user-defined)",
}


class AssetType(IntEnum):
    """Documented Revision 3.1 support-structure asset types (uint8 Extra Byte)."""

    NONE = 0
    TRANSMISSION_TOWER = 1
    UTILITY_POLE = 2
    LIGHT_POLE = 3


class ClassificationSource(IntEnum):
    """Provenance enum indicating which stage/evidence set the final class label."""

    UNSET = 0
    DALES_SPT = 1
    GROUND_FILTER = 2
    GEOMETRY_BUILDING = 3
    GEOMETRY_SUPPORT = 4
    GEOMETRY_WIRE = 5
    FUSION_RESOLVER = 6
    GRIDNET_SPECIALIST = 7
    MANUAL_OVERRIDE = 8


class HAGValidState(IntEnum):
    """Three-state Height Above Ground (HAG) validity contract (uint8 Extra Byte).

    0 = Unknown / invalid (HAG stored internally as NaN; never silently 0.0).
    1 = Valid local Delaunay triangulation over ground points.
    2 = Valid nearest-ground fallback within configured distance limit.
    """

    INVALID = 0
    VALID_DELAUNAY = 1
    VALID_NEAREST_FALLBACK = 2


class AnomalyFlag(IntFlag):
    """Non-destructive per-point anomaly bitmask (uint8 Extra Byte)."""

    NONE = 0
    ELM_LOW_NOISE = 1 << 0
    STATISTICAL_OUTLIER = 1 << 1
    INVALID_RETURN_METADATA = 1 << 2
    DUPLICATE_XY = 1 << 3
    HAG_INVALID = 1 << 4
    SYNTHETIC_GPS_TIME = 1 << 5


@dataclass(frozen=True)
class ExtraByteSpec:
    """CloudCompare-safe LAS 1.4 Extra Bytes dimension definition.

    ASPRS LAS 1.4 Extra Bytes data_type codes:
      1 = unsigned char (uint8, 'u1')
      5 = unsigned long (uint32, 'u4')
      9 = float (float32, 'f4')
    Names and descriptions strictly fit within LAS 1.4 32-byte ASCII fields.
    """

    name: str
    dtype: str
    las_data_type: int
    description: str
    default_value: float | int = 0

    def __post_init__(self) -> None:
        if len(self.name.encode("ascii")) > 32:
            raise ValueError(f"Extra Byte name exceeds 32 ASCII bytes: {self.name!r}")
        if len(self.description.encode("ascii")) > 32:
            raise ValueError(
                f"Extra Byte description exceeds 32 ASCII bytes: {self.description!r}"
            )
        if self.dtype not in {"f4", "u1", "u4"}:
            raise ValueError(f"Unsupported Extra Byte dtype: {self.dtype!r}")


# Seven Revision 3.1 CloudCompare-safe Extra Bytes dimensions
EXTRA_BYTES_SPECS: tuple[ExtraByteSpec, ...] = (
    ExtraByteSpec(
        name="confidence",
        dtype="f4",
        las_data_type=9,
        description="Calibrated class confidence",
        default_value=0.0,
    ),
    ExtraByteSpec(
        name="model_disagreement",
        dtype="f4",
        las_data_type=9,
        description="Cross-source disagreement",
        default_value=0.0,
    ),
    ExtraByteSpec(
        name="asset_type",
        dtype="u1",
        las_data_type=1,
        description="0=None 1=Tower 2=Util 3=Light",
        default_value=int(AssetType.NONE),
    ),
    ExtraByteSpec(
        name="object_id",
        dtype="u4",
        las_data_type=5,
        description="Instance object identifier",
        default_value=0,
    ),
    ExtraByteSpec(
        name="classification_source",
        dtype="u1",
        las_data_type=1,
        description="ClassificationSource enum",
        default_value=int(ClassificationSource.UNSET),
    ),
    ExtraByteSpec(
        name="hag_valid",
        dtype="u1",
        las_data_type=1,
        description="0=Invalid 1=TIN 2=Nearest",
        default_value=int(HAGValidState.INVALID),
    ),
    ExtraByteSpec(
        name="anomaly_flag",
        dtype="u1",
        las_data_type=1,
        description="Non-destructive anomaly mask",
        default_value=int(AnomalyFlag.NONE),
    ),
)

EXTRA_BYTES_BY_NAME: dict[str, ExtraByteSpec] = {
    spec.name: spec for spec in EXTRA_BYTES_SPECS
}


def is_valid_asprs_code(code: int) -> bool:
    """Return True if code is in the approved Revision 3.1 ASPRS class set."""
    return int(code) in ALLOWED_ASPRS_CODES


def get_extra_byte_spec(name: str) -> ExtraByteSpec:
    """Look up one of the 7 Revision 3.1 Extra Bytes specs by name."""
    if name not in EXTRA_BYTES_BY_NAME:
        raise KeyError(
            f"Unknown Extra Byte dimension {name!r}; expected one of {tuple(EXTRA_BYTES_BY_NAME)}"
        )
    return EXTRA_BYTES_BY_NAME[name]


def extra_bytes_dtype_map() -> dict[str, str]:
    """Return a mapping of Extra Byte name -> NumPy dtype string."""
    return {spec.name: spec.dtype for spec in EXTRA_BYTES_SPECS}
