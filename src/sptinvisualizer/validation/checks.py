"""Precondition and postcondition assertion helpers (Revision 3.1).

Enforces fail-early checks between pipeline stages and notebook cells so
corrupt arrays, broken point-index mappings, or invalid HAG states never
propagate silently downstream.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

APPROVED_ASPRS_CLASSES = frozenset({1, 2, 3, 4, 5, 6, 9, 11, 13, 14, 15, 16, 64})


class ValidationError(AssertionError):
    """Raised when a pipeline precondition or postcondition fails."""


def assert_point_count(array: Any, expected_n: int, name: str = "array") -> None:
    """Assert first dimension of `array` matches `expected_n` exactly."""
    arr = np.asarray(array)
    if arr.ndim == 0:
        raise ValidationError(f"{name}: expected >=1D array of length {expected_n}, got scalar")
    if int(arr.shape[0]) != int(expected_n):
        raise ValidationError(
            f"{name}: point count mismatch: got {arr.shape[0]}, expected {expected_n}"
        )


def assert_finite_array(
    array: Any,
    name: str = "array",
    allow_nan_mask: Optional[np.ndarray] = None,
) -> None:
    """Assert array entries are finite (except optionally where `allow_nan_mask` is True)."""
    arr = np.asarray(array)
    if allow_nan_mask is None:
        if not np.all(np.isfinite(arr)):
            n_bad = int(np.sum(~np.isfinite(arr)))
            raise ValidationError(f"{name}: contains {n_bad} non-finite values")
    else:
        mask = np.asarray(allow_nan_mask, dtype=bool)
        if mask.shape[0] != arr.shape[0]:
            raise ValidationError(
                f"{name}: allow_nan_mask length {mask.shape[0]} != array length {arr.shape[0]}"
            )
        checked = arr[~mask]
        if checked.size > 0 and not np.all(np.isfinite(checked)):
            n_bad = int(np.sum(~np.isfinite(checked)))
            raise ValidationError(f"{name}: contains {n_bad} unexpected non-finite values")


def assert_one_to_one_indices(
    indices: np.ndarray,
    expected_n: int,
    name: str = "original_indices",
) -> None:
    """Assert `indices` is a bijection onto `[0, expected_n - 1]`."""
    idx = np.asarray(indices)
    if idx.ndim != 1 or idx.shape[0] != int(expected_n):
        raise ValidationError(
            f"{name}: expected 1D array of length {expected_n}, got shape {idx.shape}"
        )
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValidationError(f"{name}: expected integer dtype, got {idx.dtype}")
    if expected_n == 0:
        return
    if int(np.min(idx)) != 0 or int(np.max(idx)) != int(expected_n) - 1:
        raise ValidationError(
            f"{name}: index range [{np.min(idx)}, {np.max(idx)}] != [0, {expected_n - 1}]"
        )
    if np.unique(idx).size != int(expected_n):
        raise ValidationError(f"{name}: contains duplicate point indices")


def assert_valid_hag(hag: np.ndarray, hag_valid: np.ndarray) -> None:
    """Verify HAG validity contract (Revision 3.1).

    - `hag_valid` values must be in {0, 1, 2}.
    - All points with `hag_valid > 0` must have finite HAG values.
    - Points with `hag_valid == 0` must NOT be silently filled with 0.0 (must be NaN).
    """
    h = np.asarray(hag, dtype=np.float64)
    v = np.asarray(hag_valid, dtype=np.uint8)
    if h.ndim != 1 or v.ndim != 1 or h.shape[0] != v.shape[0]:
        raise ValidationError(f"HAG shape mismatch: hag={h.shape}, hag_valid={v.shape}")
    invalid_codes = np.setdiff1d(np.unique(v), np.array([0, 1, 2], dtype=np.uint8))
    if invalid_codes.size > 0:
        raise ValidationError(f"hag_valid contains unsupported codes: {invalid_codes.tolist()}")

    valid_mask = v > 0
    if np.any(valid_mask) and not np.all(np.isfinite(h[valid_mask])):
        n_bad = int(np.sum(~np.isfinite(h[valid_mask])))
        raise ValidationError(f"hag_valid > 0 points have {n_bad} non-finite HAG values")

    unknown_mask = v == 0
    if np.any(unknown_mask) and np.any(np.isfinite(h[unknown_mask])):
        n_silently_finite = int(np.sum(np.isfinite(h[unknown_mask])))
        raise ValidationError(
            f"{n_silently_finite} points with hag_valid == 0 have finite HAG values "
            f"(must be NaN to prevent silent zero-height interpretation)"
        )


def assert_valid_probabilities(
    probs: np.ndarray,
    expected_n: Optional[int] = None,
    expected_c: Optional[int] = None,
    atol: float = 1e-3,
) -> None:
    """Assert probability matrix is finite, non-negative, and rows sum to ~1."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValidationError(f"probabilities must be 2D, got shape {p.shape}")
    if expected_n is not None and p.shape[0] != int(expected_n):
        raise ValidationError(f"probabilities N={p.shape[0]} != expected {expected_n}")
    if expected_c is not None and p.shape[1] != int(expected_c):
        raise ValidationError(f"probabilities C={p.shape[1]} != expected {expected_c}")
    if not np.all(np.isfinite(p)):
        raise ValidationError("probabilities contain non-finite values")
    if np.any(p < -1e-6) or np.any(p > 1.0 + 1e-6):
        raise ValidationError("probabilities contain values outside [0, 1]")
    if p.shape[0] > 0:
        row_sums = np.sum(p, axis=1)
        if not np.allclose(row_sums, 1.0, atol=atol):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValidationError(f"probability rows do not sum to 1 (max error {max_err:.6f})")


def assert_valid_asprs_classes(
    classes: np.ndarray,
    allowed_classes: Optional[Sequence[int]] = None,
) -> None:
    """Assert predicted ASPRS classes belong to the approved Revision 3.1 taxonomy."""
    arr = np.asarray(classes)
    allowed = set(APPROVED_ASPRS_CLASSES) if allowed_classes is None else set(int(c) for c in allowed_classes)
    present = set(int(c) for c in np.unique(arr))
    unexpected = sorted(present - allowed)
    if unexpected:
        raise ValidationError(f"Unexpected ASPRS class codes: {unexpected}")


def assert_resolved_classification(resolved: Any, expected_n: int) -> None:
    """Verify ResolvedClassification postconditions and exact Revision 3.1 dtypes."""
    expected_fields = {
        "asprs_class": np.uint8,
        "confidence": np.float32,
        "model_disagreement": np.float32,
        "asset_type": np.uint8,
        "object_id": np.uint32,
        "classification_source": np.uint8,
        "hag_valid": np.uint8,
        "anomaly_flag": np.uint8,
    }
    for field_name, expected_dtype in expected_fields.items():
        if not hasattr(resolved, field_name):
            raise ValidationError(f"ResolvedClassification missing required field: {field_name}")
        arr = getattr(resolved, field_name)
        assert_point_count(arr, expected_n, name=field_name)
        if np.asarray(arr).dtype != expected_dtype:
            raise ValidationError(
                f"{field_name}: expected dtype {expected_dtype}, got {np.asarray(arr).dtype}"
            )
    assert_finite_array(resolved.confidence, name="confidence")
    assert_finite_array(resolved.model_disagreement, name="model_disagreement")
    assert_valid_asprs_classes(resolved.asprs_class)


def assert_stage_preconditions(conditions: Mapping[str, bool], stage_name: str) -> None:
    """Assert all named boolean preconditions hold before executing a stage."""
    failed = [name for name, ok in conditions.items() if not bool(ok)]
    if failed:
        raise ValidationError(
            f"Stage '{stage_name}' preconditions failed: {', '.join(failed)}"
        )
