"""Neural model adapters for SPTinVisualizer v8 (Revision 3.1)."""

from .base import AbstractModelAdapter, EnvironmentCheckResult, InferenceResult
from .dales_spt import (
    DALES_CLASSES,
    DalesPreprocessSpec,
    DalesSPTAdapter,
    build_subprocess_env,
    extract_dales_intensity_params,
    inspect_official_dales_config,
    restore_full_resolution,
    verify_checkpoint_sha256,
    verify_graph_structure,
)

__all__ = [
    "AbstractModelAdapter",
    "EnvironmentCheckResult",
    "InferenceResult",
    "DALES_CLASSES",
    "DalesPreprocessSpec",
    "DalesSPTAdapter",
    "build_subprocess_env",
    "extract_dales_intensity_params",
    "inspect_official_dales_config",
    "restore_full_resolution",
    "verify_checkpoint_sha256",
    "verify_graph_structure",
]

from .gridnet_spt import GridNetElectricalEvidence, GridNetTileGateResult, discover_gridnet_artifacts, extract_gridnet_electrical_evidence, normalize_rgb_for_gridnet
