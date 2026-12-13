"""Canonical hierarchical ontology for SPTinVisualizer v8 (Revision 3.1).

Explicitly models parent categories so coarse neural predictions are never
arbitrarily split into unvalidated child classes:
- TERRAIN_SURFACE -> (GROUND=2, ROAD=11)
- SUPPORT_STRUCTURE -> (UTILITY_POLE=64/asset_type=2, LIGHT_POLE=64/asset_type=3,
                        TRANSMISSION_TOWER=15/asset_type=1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

# Approved Revision 3.1 ASPRS LAS 1.4 class codes
ASPRS_UNCLASSIFIED: int = 1
ASPRS_GROUND: int = 2
ASPRS_LOW_VEGETATION: int = 3
ASPRS_MEDIUM_VEGETATION: int = 4
ASPRS_HIGH_VEGETATION: int = 5
ASPRS_BUILDING: int = 6
ASPRS_WATER: int = 9
ASPRS_ROAD: int = 11
ASPRS_WIRE_GUARD: int = 13
ASPRS_WIRE_CONDUCTOR: int = 14
ASPRS_TRANSMISSION_TOWER: int = 15
ASPRS_WIRE_CONNECTOR: int = 16
ASPRS_FENCE: int = 20
ASPRS_UTILITY_LIGHT_POLE: int = 64

# Approved Revision 3.1 asset_type codes
ASSET_TYPE_NONE: int = 0
ASSET_TYPE_TRANSMISSION_TOWER: int = 1
ASSET_TYPE_UTILITY_POLE: int = 2
ASSET_TYPE_LIGHT_POLE: int = 3

# Canonical parent-level ontology vector ordering (used for aligned JSD & fusion)
CANONICAL_PARENT_CLASSES: Tuple[str, ...] = (
    "TERRAIN_SURFACE",
    "VEGETATION",
    "BUILDING",
    "WIRE_CONDUCTOR",
    "SUPPORT_STRUCTURE",
    "WATER",
    "OTHER_UNCLASSIFIED",
)

# Official DALES 8 semantic class order (ground=0..buildings=7)
DALES_CLASS_NAMES: Tuple[str, ...] = (
    "ground",
    "vegetation",
    "cars",
    "trucks",
    "power_lines",
    "fences",
    "poles",
    "buildings",
)


@dataclass(frozen=True)
class CanonicalClassSpec:
    """Metadata for a canonical ontology node (parent or child)."""

    name: str
    parent: Optional[str]
    asprs_class: Optional[int]
    asset_type: int = ASSET_TYPE_NONE
    is_parent: bool = False


class CanonicalHierarchicalOntology:
    """Revision 3.1 hierarchical canonical ontology and DALES mapper."""

    PARENT_TO_CHILDREN: Dict[str, Tuple[str, ...]] = {
        "TERRAIN_SURFACE": ("GROUND", "ROAD"),
        "SUPPORT_STRUCTURE": ("UTILITY_POLE", "LIGHT_POLE", "TRANSMISSION_TOWER"),
    }

    SPECS: Dict[str, CanonicalClassSpec] = {
        # Parent categories
        "TERRAIN_SURFACE": CanonicalClassSpec(
            name="TERRAIN_SURFACE", parent=None, asprs_class=None, is_parent=True
        ),
        "SUPPORT_STRUCTURE": CanonicalClassSpec(
            name="SUPPORT_STRUCTURE", parent=None, asprs_class=None, is_parent=True
        ),
        # Terrain children
        "GROUND": CanonicalClassSpec(
            name="GROUND", parent="TERRAIN_SURFACE", asprs_class=ASPRS_GROUND
        ),
        "ROAD": CanonicalClassSpec(
            name="ROAD", parent="TERRAIN_SURFACE", asprs_class=ASPRS_ROAD
        ),
        # Support children
        "UTILITY_POLE": CanonicalClassSpec(
            name="UTILITY_POLE",
            parent="SUPPORT_STRUCTURE",
            asprs_class=ASPRS_UTILITY_LIGHT_POLE,
            asset_type=ASSET_TYPE_UTILITY_POLE,
        ),
        "LIGHT_POLE": CanonicalClassSpec(
            name="LIGHT_POLE",
            parent="SUPPORT_STRUCTURE",
            asprs_class=ASPRS_UTILITY_LIGHT_POLE,
            asset_type=ASSET_TYPE_LIGHT_POLE,
        ),
        "TRANSMISSION_TOWER": CanonicalClassSpec(
            name="TRANSMISSION_TOWER",
            parent="SUPPORT_STRUCTURE",
            asprs_class=ASPRS_TRANSMISSION_TOWER,
            asset_type=ASSET_TYPE_TRANSMISSION_TOWER,
        ),
        # Direct canonical categories
        "VEGETATION": CanonicalClassSpec(
            name="VEGETATION", parent=None, asprs_class=ASPRS_MEDIUM_VEGETATION
        ),
        "BUILDING": CanonicalClassSpec(
            name="BUILDING", parent=None, asprs_class=ASPRS_BUILDING
        ),
        "WIRE_CONDUCTOR": CanonicalClassSpec(
            name="WIRE_CONDUCTOR", parent=None, asprs_class=ASPRS_WIRE_CONDUCTOR
        ),
        "WIRE_GUARD": CanonicalClassSpec(
            name="WIRE_GUARD", parent=None, asprs_class=ASPRS_WIRE_GUARD
        ),
        "WIRE_CONNECTOR": CanonicalClassSpec(
            name="WIRE_CONNECTOR", parent=None, asprs_class=ASPRS_WIRE_CONNECTOR
        ),
        "WATER": CanonicalClassSpec(
            name="WATER", parent=None, asprs_class=ASPRS_WATER
        ),
        "OTHER_UNCLASSIFIED": CanonicalClassSpec(
            name="OTHER_UNCLASSIFIED", parent=None, asprs_class=ASPRS_UNCLASSIFIED
        ),
    }

    PARENT_CLASSES: Tuple[str, ...] = CANONICAL_PARENT_CLASSES

    @classmethod
    def get_children(cls, parent_name: str) -> Tuple[str, ...]:
        """Return child class names for a parent category."""
        return cls.PARENT_TO_CHILDREN.get(parent_name, ())

    @classmethod
    def get_spec(cls, name: str) -> CanonicalClassSpec:
        """Return CanonicalClassSpec for a canonical class name."""
        if name not in cls.SPECS:
            raise KeyError(f"Unknown canonical class: {name}")
        return cls.SPECS[name]

    @classmethod
    def map_dales_to_canonical(
        cls,
        dales_probs: np.ndarray,
        has_unknown_class: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Map DALES 8-class probabilities strictly to canonical parent-level probabilities.

        DALES Ground (idx 0) maps strictly to TERRAIN_SURFACE (never arbitrarily
        split into GROUND vs ROAD). DALES Poles (idx 6) maps strictly to
        SUPPORT_STRUCTURE (never arbitrarily split into UTILITY_POLE, LIGHT_POLE,
        or TRANSMISSION_TOWER).

        Args:
            dales_probs: Array of shape (N, 8) (or (N, 9) when `has_unknown_class=True`
                with index 0 = unknown/unclassified and indices 1..8 = DALES 8 classes).
            has_unknown_class: Set True if column 0 is an extra unknown class.

        Returns:
            Dict mapping each canonical parent class name in `CANONICAL_PARENT_CLASSES`
            to a float32 array of shape (N,), plus `"aligned_matrix"` of shape (N, 7)
            matching `CANONICAL_PARENT_CLASSES` order.
        """
        probs = np.asarray(dales_probs, dtype=np.float32)
        if probs.ndim != 2:
            raise ValueError(f"dales_probs must be 2D (N, C), got shape {probs.shape}")

        expected_cols = 9 if has_unknown_class else 8
        if probs.shape[1] != expected_cols:
            raise ValueError(
                f"Expected {expected_cols} columns for DALES probabilities "
                f"(has_unknown_class={has_unknown_class}), got {probs.shape[1]}"
            )

        if not np.all(np.isfinite(probs)):
            raise ValueError("dales_probs contains non-finite values (NaN or Inf)")
        if np.any(probs < -1e-6):
            raise ValueError("dales_probs contains negative probabilities")

        probs = np.clip(probs, 0.0, 1.0)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        probs = np.where(row_sums > 0, probs / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)

        n_points = probs.shape[0]
        offset = 1 if has_unknown_class else 0

        # DALES indices: 0:ground, 1:vegetation, 2:cars, 3:trucks, 4:power_lines, 5:fences, 6:poles, 7:buildings
        terrain_surface = probs[:, offset + 0].copy()
        vegetation = probs[:, offset + 1].copy()
        other_unclassified = (
            probs[:, offset + 2] + probs[:, offset + 3] + probs[:, offset + 5]
            + (probs[:, 0] if has_unknown_class else 0.0)
        ).astype(np.float32)
        wire_conductor = probs[:, offset + 4].copy()
        support_structure = probs[:, offset + 6].copy()
        building = probs[:, offset + 7].copy()
        water = np.zeros(n_points, dtype=np.float32)

        aligned = np.column_stack(
            [
                terrain_surface,
                vegetation,
                building,
                wire_conductor,
                support_structure,
                water,
                other_unclassified,
            ]
        ).astype(np.float32)

        return {
            "TERRAIN_SURFACE": terrain_surface,
            "VEGETATION": vegetation,
            "BUILDING": building,
            "WIRE_CONDUCTOR": wire_conductor,
            "SUPPORT_STRUCTURE": support_structure,
            "WATER": water,
            "OTHER_UNCLASSIFIED": other_unclassified,
            "aligned_matrix": aligned,
        }

    @classmethod
    def to_aligned_matrix(cls, canonical_probs: Mapping[str, np.ndarray]) -> np.ndarray:
        """Convert a canonical probability dict to an aligned (N, C) float32 matrix."""
        if "aligned_matrix" in canonical_probs:
            mat = np.asarray(canonical_probs["aligned_matrix"], dtype=np.float32)
            if mat.ndim == 2 and mat.shape[1] == len(cls.PARENT_CLASSES):
                return mat
        cols = []
        n_points: Optional[int] = None
        for name in cls.PARENT_CLASSES:
            if name in canonical_probs:
                arr = np.asarray(canonical_probs[name], dtype=np.float32)
                n_points = arr.shape[0] if n_points is None else n_points
                cols.append(arr)
            else:
                cols.append(None)
        if n_points is None:
            raise ValueError("canonical_probs contains no recognized canonical class arrays")
        filled = [c if c is not None else np.zeros(n_points, dtype=np.float32) for c in cols]
        return np.column_stack(filled).astype(np.float32)


def map_dales_to_canonical(
    dales_probs: np.ndarray,
    has_unknown_class: bool = False,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper around `CanonicalHierarchicalOntology.map_dales_to_canonical`."""
    return CanonicalHierarchicalOntology.map_dales_to_canonical(
        dales_probs, has_unknown_class=has_unknown_class
    )
