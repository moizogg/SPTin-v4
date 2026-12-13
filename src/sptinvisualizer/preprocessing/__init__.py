"""Preprocessing modules for SPTinVisualizer v8 (Revision 3.1)."""

from .anomaly_flags import (
    ANOMALY_HIGH_ISOLATED,
    ANOMALY_LOW_ELM,
    ANOMALY_STATISTICAL_OUTLIER,
    compute_anomaly_flags,
)
from .dtm import DTMResult, generate_dtm
from .features import compute_pca_features
from .ground import (
    GroundFilterConfig,
    GroundResult,
    audit_return_distribution,
    run_ground_filtering,
)
from .hag import (
    HAG_INVALID,
    HAG_VALID_DELAUNAY,
    HAG_VALID_NEAREST,
    HAGResult,
    compute_hag_with_validity,
)
from .inspection import (
    DEFAULT_EXPECTED_PROFILE,
    compute_file_sha256,
    inspect_las_file,
)

__all__ = [
    "DEFAULT_EXPECTED_PROFILE",
    "compute_file_sha256",
    "inspect_las_file",
    "ANOMALY_STATISTICAL_OUTLIER",
    "ANOMALY_LOW_ELM",
    "ANOMALY_HIGH_ISOLATED",
    "compute_anomaly_flags",
    "GroundFilterConfig",
    "GroundResult",
    "audit_return_distribution",
    "run_ground_filtering",
    "DTMResult",
    "generate_dtm",
    "HAG_INVALID",
    "HAG_VALID_DELAUNAY",
    "HAG_VALID_NEAREST",
    "HAGResult",
    "compute_hag_with_validity",
    "compute_pca_features",
]
