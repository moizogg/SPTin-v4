"""Geometric evidence and refinement modules for SPTinVisualizer v8 (Revision 3.1)."""

from .buildings import BuildingEvidence, extract_building_evidence
from .catenary import CatenaryFitResult, fit_catenary_ransac
from .poles import SupportCandidates, extract_pole_candidates
from .towers import (
    ASSET_TYPE_GENERIC_SUPPORT,
    ASSET_TYPE_LIGHT_POLE,
    ASSET_TYPE_TRANSMISSION_TOWER,
    ASSET_TYPE_UTILITY_POLE,
    SupportClassificationResult,
    classify_support_structures,
)
from .wire_candidates import (
    SpanHypothesis,
    WireExtractionResult,
    extract_conductor_candidates,
    pair_plausible_spans,
)

__all__ = [
    "ASSET_TYPE_GENERIC_SUPPORT",
    "ASSET_TYPE_LIGHT_POLE",
    "ASSET_TYPE_TRANSMISSION_TOWER",
    "ASSET_TYPE_UTILITY_POLE",
    "BuildingEvidence",
    "CatenaryFitResult",
    "SpanHypothesis",
    "SupportCandidates",
    "SupportClassificationResult",
    "WireExtractionResult",
    "classify_support_structures",
    "extract_building_evidence",
    "extract_conductor_candidates",
    "extract_pole_candidates",
    "fit_catenary_ransac",
    "pair_plausible_spans",
]
