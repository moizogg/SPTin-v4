"""Temperature scaling calibration for neural logits (Revision 3.1).

Strictly fits temperature ONLY when labelled validation targets are provided.
When uncalibrated, remains identity (T=1.0) and emits a warning rather than
fabricating calibration parameters.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import minimize_scalar


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _cross_entropy_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    target_logits = shifted[np.arange(logits.shape[0]), labels]
    return float(np.mean(log_sum_exp - target_logits))


def _expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(probs.shape[0], 1)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator.

    Fits a single scalar temperature `T > 0` by minimizing validation negative
    log-likelihood ONLY when genuine labelled targets are provided.
    """

    def __init__(
        self,
        t_bounds: tuple[float, float] = (0.05, 20.0),
        warn_if_uncalibrated: bool = True,
    ) -> None:
        if t_bounds[0] <= 0 or t_bounds[1] <= t_bounds[0]:
            raise ValueError(f"Invalid t_bounds: {t_bounds}")
        self.t_bounds = (float(t_bounds[0]), float(t_bounds[1]))
        self.warn_if_uncalibrated = bool(warn_if_uncalibrated)
        self.temperature: float = 1.0
        self.is_calibrated: bool = False
        self.calibration_metrics: Dict[str, Any] = {}

    def fit(
        self,
        logits: np.ndarray,
        labels: Optional[np.ndarray],
        ignore_index: Optional[int] = None,
    ) -> "TemperatureScaler":
        """Fit temperature strictly on labelled validation targets.

        Raises:
            ValueError: If `labels` is None, empty, or contains fewer than 2
                valid labelled samples.
        """
        if labels is None:
            raise ValueError(
                "TemperatureScaler.fit requires genuine labelled validation targets; "
                "refusing to fabricate calibration without labels."
            )

        logits_arr = np.asarray(logits, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)
        if logits_arr.ndim != 2:
            raise ValueError(f"logits must be 2D (N, C), got {logits_arr.shape}")
        if labels_arr.ndim != 1 or labels_arr.shape[0] != logits_arr.shape[0]:
            raise ValueError(
                f"labels shape {labels_arr.shape} does not match logits N={logits_arr.shape[0]}"
            )

        n_classes = logits_arr.shape[1]
        valid = np.all(np.isfinite(logits_arr), axis=1) & (labels_arr >= 0) & (labels_arr < n_classes)
        if ignore_index is not None:
            valid &= labels_arr != int(ignore_index)

        n_valid = int(np.sum(valid))
        if n_valid < 2:
            raise ValueError(
                f"TemperatureScaler.fit requires at least 2 valid labelled samples, got {n_valid}."
            )

        v_logits = logits_arr[valid]
        v_labels = labels_arr[valid]

        nll_before = _cross_entropy_nll(v_logits, v_labels, temperature=1.0)
        ece_before = _expected_calibration_error(_softmax(v_logits), v_labels)

        res = minimize_scalar(
            lambda t: _cross_entropy_nll(v_logits, v_labels, temperature=t),
            bounds=self.t_bounds,
            method="bounded",
        )
        if not res.success or not np.isfinite(res.x):
            raise RuntimeError(f"Temperature optimization failed: {res.message}")

        self.temperature = float(res.x)
        self.is_calibrated = True

        nll_after = _cross_entropy_nll(v_logits, v_labels, temperature=self.temperature)
        ece_after = _expected_calibration_error(_softmax(v_logits / self.temperature), v_labels)
        self.calibration_metrics = {
            "n_samples": n_valid,
            "temperature": self.temperature,
            "nll_before": nll_before,
            "nll_after": nll_after,
            "ece_before": ece_before,
            "ece_after": ece_after,
        }
        return self

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        """Scale logits by fitted temperature (identity T=1.0 if uncalibrated)."""
        if not self.is_calibrated and self.warn_if_uncalibrated:
            warnings.warn(
                "TemperatureScaler is uncalibrated (no validation labels fitted); "
                "using identity scaling T=1.0.",
                UserWarning,
                stacklevel=2,
            )
        arr = np.asarray(logits, dtype=np.float32)
        return (arr / np.float32(self.temperature)).astype(np.float32)

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated softmax probabilities (identity T=1.0 if uncalibrated)."""
        scaled = self.transform_logits(logits)
        return _softmax(scaled).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "is_calibrated": self.is_calibrated,
            "t_bounds": list(self.t_bounds),
            "calibration_metrics": dict(self.calibration_metrics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TemperatureScaler":
        bounds = tuple(data.get("t_bounds", (0.05, 20.0)))
        scaler = cls(t_bounds=(float(bounds[0]), float(bounds[1])))
        scaler.temperature = float(data.get("temperature", 1.0))
        scaler.is_calibrated = bool(data.get("is_calibrated", False))
        scaler.calibration_metrics = dict(data.get("calibration_metrics", {}))
        return scaler
