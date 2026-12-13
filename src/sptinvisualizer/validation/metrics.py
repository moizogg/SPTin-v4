"""Classification summary and evaluation metrics (Revision 3.1).

Provides per-class counts and percentages for unlabeled production runs, and
per-class IoU / F1 / precision / recall strictly when ground-truth labels
are provided.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

DEFAULT_ASPRS_CLASS_NAMES: Dict[int, str] = {
    1: "Unclassified",
    2: "Ground",
    3: "Low Vegetation",
    4: "Medium Vegetation",
    5: "High Vegetation",
    6: "Building",
    9: "Water",
    11: "Road Surface",
    13: "Wire Guard",
    14: "Wire Conductor",
    15: "Transmission Tower",
    16: "Wire-Structure Connector",
    64: "Utility / Light Pole",
}


def compute_class_counts(
    labels: np.ndarray,
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[int, int]:
    """Return sorted `{class_code: point_count}` dictionary."""
    arr = np.asarray(labels)
    if arr.size == 0:
        return {}
    unique_vals, counts = np.unique(arr, return_counts=True)
    return {int(k): int(v) for k, v in zip(unique_vals, counts)}


def compute_class_percentages(
    labels: np.ndarray,
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[int, float]:
    """Return sorted `{class_code: percentage_0_to_100}` dictionary."""
    arr = np.asarray(labels)
    total = int(arr.size)
    if total == 0:
        return {}
    counts = compute_class_counts(arr)
    return {int(k): float(100.0 * v / total) for k, v in counts.items()}


def compute_classification_summary(
    labels: np.ndarray,
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    """Return structured per-class counts, percentages, and human-readable names."""
    names = class_names if class_names is not None else DEFAULT_ASPRS_CLASS_NAMES
    counts = compute_class_counts(labels)
    pcts = compute_class_percentages(labels)
    total = int(np.asarray(labels).size)
    per_class = []
    for code, count in counts.items():
        per_class.append(
            {
                "class_code": int(code),
                "class_name": str(names.get(int(code), f"Class {code}")),
                "count": int(count),
                "percentage": float(pcts[code]),
            }
        )
    return {
        "total_points": total,
        "class_counts": counts,
        "class_percentages": pcts,
        "per_class": per_class,
    }


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Optional[Sequence[int]] = None,
    ignore_classes: Optional[Sequence[int]] = None,
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    """Compute per-class IoU, F1, precision, recall, and macro averages when GT is provided.

    Raises:
        ValueError: If `y_true` and `y_pred` have mismatched shapes or are empty.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError(f"y_true {yt.shape} and y_pred {yp.shape} must be 1D arrays of identical length")
    if yt.size == 0:
        raise ValueError("Cannot compute evaluation metrics on empty arrays")

    ignore_set = set(int(c) for c in (ignore_classes or ()))
    valid_mask = np.ones(yt.size, dtype=bool)
    for ic in ignore_set:
        valid_mask &= yt != ic

    yt_v = yt[valid_mask]
    yp_v = yp[valid_mask]
    if yt_v.size == 0:
        raise ValueError("No valid ground-truth samples remain after applying ignore_classes")

    if classes is None:
        eval_classes = sorted(set(int(c) for c in np.unique(np.concatenate([yt_v, yp_v]))) - ignore_set)
    else:
        eval_classes = [int(c) for c in classes if int(c) not in ignore_set]

    names = class_names if class_names is not None else DEFAULT_ASPRS_CLASS_NAMES
    per_class: Dict[int, Dict[str, Any]] = {}
    ious: list[float] = []
    f1s: list[float] = []

    for c in eval_classes:
        t_pos = yt_v == c
        p_pos = yp_v == c
        tp = int(np.sum(t_pos & p_pos))
        fp = int(np.sum((~t_pos) & p_pos))
        fn = int(np.sum(t_pos & (~p_pos)))
        support = int(np.sum(t_pos))

        denom_iou = tp + fp + fn
        iou = float(tp / denom_iou) if denom_iou > 0 else float("nan")
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")

        per_class[c] = {
            "class_name": str(names.get(c, f"Class {c}")),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "iou": iou,
        }
        if np.isfinite(iou):
            ious.append(iou)
        if np.isfinite(f1):
            f1s.append(f1)

    overall_accuracy = float(np.mean(yt_v == yp_v))
    return {
        "n_evaluated": int(yt_v.size),
        "overall_accuracy": overall_accuracy,
        "macro_miou": float(np.mean(ious)) if ious else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "per_class": per_class,
    }
