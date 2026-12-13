"""Validation metrics, assertions, and report writers (Revision 3.1)."""

from .checks import (
    APPROVED_ASPRS_CLASSES,
    ValidationError,
    assert_finite_array,
    assert_one_to_one_indices,
    assert_point_count,
    assert_resolved_classification,
    assert_stage_preconditions,
    assert_valid_asprs_classes,
    assert_valid_hag,
    assert_valid_probabilities,
)
from .metrics import (
    DEFAULT_ASPRS_CLASS_NAMES,
    compute_class_counts,
    compute_class_percentages,
    compute_classification_summary,
    compute_per_class_metrics,
)
from .reports import (
    write_execution_manifest,
    write_ground_report,
    write_inference_report,
    write_input_report,
    write_json_report,
    write_markdown_report,
    write_point_preservation_report,
)

__all__ = [
    "APPROVED_ASPRS_CLASSES",
    "DEFAULT_ASPRS_CLASS_NAMES",
    "ValidationError",
    "assert_finite_array",
    "assert_one_to_one_indices",
    "assert_point_count",
    "assert_resolved_classification",
    "assert_stage_preconditions",
    "assert_valid_asprs_classes",
    "assert_valid_hag",
    "assert_valid_probabilities",
    "compute_class_counts",
    "compute_class_percentages",
    "compute_classification_summary",
    "compute_per_class_metrics",
    "write_execution_manifest",
    "write_ground_report",
    "write_inference_report",
    "write_input_report",
    "write_json_report",
    "write_markdown_report",
    "write_point_preservation_report",
]
