"""Module C: Multi-Orientation 3D Building, Facade, Boundary Wall & Rooftop Clutter Engine."""

from .building_structure import (
    COMP_BOUNDARY_WALL,
    COMP_FACADE,
    COMP_NONE,
    COMP_ROOF,
    COMP_ROOFTOP_CLUTTER,
    BuildingHypothesis,
    BuildingStructureConfig,
    BuildingStructureResult,
    MultiScaleGeometry,
    PlanarPrimitive,
    compute_multiscale_geometry,
    run_building_structure_engine,
)

__all__ = [
    "COMP_BOUNDARY_WALL",
    "COMP_FACADE",
    "COMP_NONE",
    "COMP_ROOF",
    "COMP_ROOFTOP_CLUTTER",
    "BuildingHypothesis",
    "BuildingStructureConfig",
    "BuildingStructureResult",
    "MultiScaleGeometry",
    "PlanarPrimitive",
    "compute_multiscale_geometry",
    "run_building_structure_engine",
]
