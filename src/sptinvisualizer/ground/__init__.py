"""Module B: Modality-aware Ground Candidates, Roof-Immune DTM, and HAG Reliability Engine."""

from .ground_engine import (
    HAG_DIRECT_MEASURED,
    HAG_EXTRAPOLATED_UNSUPPORTED,
    HAG_INTERPOLATED_LOCAL,
    HAG_INVALID,
    GroundEngineConfig,
    GroundEngineResult,
    run_ground_engine,
    save_ground_qa_figures,
)

__all__ = [
    "HAG_DIRECT_MEASURED",
    "HAG_EXTRAPOLATED_UNSUPPORTED",
    "HAG_INTERPOLATED_LOCAL",
    "HAG_INVALID",
    "GroundEngineConfig",
    "GroundEngineResult",
    "run_ground_engine",
    "save_ground_qa_figures",
]
