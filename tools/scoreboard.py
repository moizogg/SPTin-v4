# tools/scoreboard.py
"""Classification accuracy scoreboard and confusion matrix against reference ASPRS classes."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")

_REF_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("ground", (C.CLS_GROUND,)),
    ("veg", (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)),
    ("building", (C.CLS_BUILDING,)),
)
_PRED_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("ground", (C.CLS_GROUND,)),
    ("veg", (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)),
    ("building", (C.CLS_BUILDING,)),
    ("fence", (C.CLS_FENCE,)),
    ("other", (C.CLS_UNCLASSIFIED,)),
)
_EXACT_VEG_CLASSES: tuple[tuple[str, int], ...] = (
    ("veg_low_3", C.CLS_LOW_VEG),
    ("veg_med_4", C.CLS_MED_VEG),
    ("veg_high_5", C.CLS_HIGH_VEG),
)


def _valid_ref_mask(ref: np.ndarray) -> np.ndarray:
    """Return boolean mask of points with valid reference classes (2, 3, 4, 5, 6)."""
    valid_codes = (
        C.CLS_GROUND,
        C.CLS_LOW_VEG,
        C.CLS_MED_VEG,
        C.CLS_HIGH_VEG,
        C.CLS_BUILDING,
    )
    return np.isin(ref, valid_codes)


def _binary_metrics(pred_m: np.ndarray, ref_m: np.ndarray) -> dict[str, float | int]:
    """Compute IoU, precision, recall, TP, FP, FN, and support for boolean masks."""
    tp = int(np.count_nonzero(pred_m & ref_m))
    fp = int(np.count_nonzero(pred_m & ~ref_m))
    fn = int(np.count_nonzero(~pred_m & ref_m))
    support = tp + fn
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": support,
    }


def scoreboard(pred: np.ndarray, ref: np.ndarray) -> pd.DataFrame:
    """Compute per-group IoU, precision, recall, and exact vegetation-class IoU.

    Only points whose reference class is in ``{2, 3, 4, 5, 6}`` are evaluated;
    all other reference codes are excluded from every metric.

    Args:
        pred: Predicted ASPRS classification array of shape ``(N,)`` (uint8/int).
        ref: Reference ASPRS classification array of shape ``(N,)`` (uint8/int).

    Returns:
        ``pandas.DataFrame`` indexed by group/class name with columns
        ``iou``, ``precision``, ``recall``, ``tp``, ``fp``, ``fn``, and ``support``.
    """
    pred_arr = np.asarray(pred, dtype=np.int32)
    ref_arr = np.asarray(ref, dtype=np.int32)
    if pred_arr.shape != ref_arr.shape or pred_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D pred and ref arrays of equal length, got {pred_arr.shape} vs {ref_arr.shape}"
        )

    valid = _valid_ref_mask(ref_arr)
    p_val = pred_arr[valid]
    r_val = ref_arr[valid]

    rows: list[dict[str, object]] = []
    for name, codes in _REF_GROUPS:
        m = _binary_metrics(np.isin(p_val, codes), np.isin(r_val, codes))
        rows.append({"group": name, **m})

    for name, code in _EXACT_VEG_CLASSES:
        m = _binary_metrics(p_val == code, r_val == code)
        rows.append({"group": name, **m})

    return pd.DataFrame(rows).set_index("group")


def confusion_table(pred: np.ndarray, ref: np.ndarray) -> pd.DataFrame:
    """Compute row-normalized confusion matrix in percent for valid reference points.

    Args:
        pred: Predicted ASPRS classification array of shape ``(N,)``.
        ref: Reference ASPRS classification array of shape ``(N,)``.

    Returns:
        ``pandas.DataFrame`` with rows ``ground``, ``veg``, ``building`` and columns
        ``ground``, ``veg``, ``building``, ``fence``, ``other`` in percent (0..100).
    """
    pred_arr = np.asarray(pred, dtype=np.int32)
    ref_arr = np.asarray(ref, dtype=np.int32)
    if pred_arr.shape != ref_arr.shape or pred_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D pred and ref arrays of equal length, got {pred_arr.shape} vs {ref_arr.shape}"
        )

    valid = _valid_ref_mask(ref_arr)
    p_val = pred_arr[valid]
    r_val = ref_arr[valid]

    known_pred_codes = (
        C.CLS_GROUND,
        C.CLS_LOW_VEG,
        C.CLS_MED_VEG,
        C.CLS_HIGH_VEG,
        C.CLS_BUILDING,
        C.CLS_FENCE,
    )
    pred_masks = {
        "ground": p_val == C.CLS_GROUND,
        "veg": np.isin(p_val, (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)),
        "building": p_val == C.CLS_BUILDING,
        "fence": p_val == C.CLS_FENCE,
        "other": ~np.isin(p_val, known_pred_codes),
    }

    data: dict[str, dict[str, float]] = {}
    for r_name, r_codes in _REF_GROUPS:
        r_mask = np.isin(r_val, r_codes)
        denom = int(np.count_nonzero(r_mask))
        row: dict[str, float] = {}
        for p_name, _ in _PRED_GROUPS:
            if denom == 0:
                row[p_name] = float("nan")
            else:
                cnt = int(np.count_nonzero(r_mask & pred_masks[p_name]))
                row[p_name] = 100.0 * float(cnt) / float(denom)
        data[r_name] = row

    return pd.DataFrame.from_dict(data, orient="index")


def main(pred_path: str, ref_path: str) -> None:
    """Load two LAS/LAZ files, verify equal point counts, and print scoreboard & confusion."""
    import laspy

    pred_las = laspy.read(pred_path)
    ref_las = laspy.read(ref_path)
    pred_cls = np.asarray(pred_las.classification, dtype=np.uint8)
    ref_cls = np.asarray(ref_las.classification, dtype=np.uint8)
    assert pred_cls.shape == ref_cls.shape, (
        f"Point count mismatch: pred={pred_cls.shape[0]} vs ref={ref_cls.shape[0]}"
    )

    df = scoreboard(pred_cls, ref_cls)
    cm = confusion_table(pred_cls, ref_cls)
    print("=== Scoreboard ===")
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== Confusion Matrix (%) ===")
    print(cm.to_string(float_format=lambda v: f"{v:6.2f}"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m tools.scoreboard <pred_file> <reference_file>")
    main(sys.argv[1], sys.argv[2])
