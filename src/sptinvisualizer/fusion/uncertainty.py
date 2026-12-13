"""Uncertainty quantification and abstention logic (Revision 3.1).

Computes Jensen-Shannon divergence (JSD) strictly on ontology-aligned
probability vectors and applies confidence/disagreement abstention to
ASPRS Class 1 (Unclassified).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

ASPRS_UNCLASSIFIED: int = 1


def compute_jsd(
    prob_distributions_aligned: Union[np.ndarray, Sequence[np.ndarray]],
    weights: Optional[Sequence[float]] = None,
    base: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute per-point Jensen-Shannon divergence across ontology-aligned distributions.

    Args:
        prob_distributions_aligned: Sequence of M probability matrices each of shape (N, C),
            or a single 3D array of shape (M, N, C), strictly aligned to the same
            canonical ontology classes.
        weights: Optional non-negative weights of length M (normalized to sum to 1).
        base: Logarithm base (default 2.0, bounding JSD in [0, 1] for M=2).
        eps: Numerical stability floor.

    Returns:
        1D float32 array of shape (N,) with per-point JSD values.
    """
    if isinstance(prob_distributions_aligned, np.ndarray):
        if prob_distributions_aligned.ndim == 2:
            # Single model: zero inter-model disagreement
            return np.zeros(prob_distributions_aligned.shape[0], dtype=np.float32)
        if prob_distributions_aligned.ndim != 3:
            raise ValueError(
                f"Expected 3D array (M, N, C) or sequence of (N, C) arrays, got {prob_distributions_aligned.shape}"
            )
        stacked = np.asarray(prob_distributions_aligned, dtype=np.float64)
    else:
        dist_list = [np.asarray(p, dtype=np.float64) for p in prob_distributions_aligned]
        if len(dist_list) == 0:
            raise ValueError("prob_distributions_aligned must contain at least one distribution")
        ref_shape = dist_list[0].shape
        if len(ref_shape) != 2:
            raise ValueError(f"Each distribution must be 2D (N, C), got {ref_shape}")
        for idx, arr in enumerate(dist_list[1:], start=1):
            if arr.shape != ref_shape:
                raise ValueError(
                    f"Ontology alignment mismatch: distribution 0 has shape {ref_shape}, "
                    f"distribution {idx} has shape {arr.shape}"
                )
        if len(dist_list) == 1:
            return np.zeros(ref_shape[0], dtype=np.float32)
        stacked = np.stack(dist_list, axis=0)

    n_models, n_points, _ = stacked.shape
    if n_models == 1:
        return np.zeros(n_points, dtype=np.float32)

    if not np.all(np.isfinite(stacked)):
        raise ValueError("prob_distributions_aligned contains non-finite values")
    if np.any(stacked < -1e-6):
        raise ValueError("prob_distributions_aligned contains negative values")

    if weights is None:
        w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != n_models or np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError(f"Invalid weights for {n_models} distributions: {weights}")
        w = w / np.sum(w)

    # Normalize each distribution safely
    clipped = np.clip(stacked, 0.0, None)
    sums = np.sum(clipped, axis=2, keepdims=True)
    probs = np.where(sums > 0, clipped / np.maximum(sums, eps), 1.0 / stacked.shape[2])

    log_base = np.log(base)

    def _entropy(p: np.ndarray) -> np.ndarray:
        p_safe = np.clip(p, eps, 1.0)
        return -np.sum(np.where(p > 0, p * (np.log(p_safe) / log_base), 0.0), axis=-1)

    mixture = np.tensordot(w, probs, axes=([0], [0]))  # (N, C)
    h_mixture = _entropy(mixture)
    h_components = np.tensordot(w, _entropy(probs), axes=([0], [0]))
    jsd = np.clip(h_mixture - h_components, 0.0, None)
    return jsd.astype(np.float32)


def apply_abstention(
    labels: np.ndarray,
    confidence: np.ndarray,
    jsd: np.ndarray,
    min_confidence: float = 0.45,
    max_jsd: float = 0.35,
    unclassified_code: int = ASPRS_UNCLASSIFIED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Abstain low-confidence or high-disagreement points to ASPRS Class 1.

    Args:
        labels: 1D array of predicted ASPRS class codes of shape (N,).
        confidence: 1D array of per-point confidence scores in [0, 1] of shape (N,).
        jsd: 1D array of per-point model disagreement (JSD) of shape (N,).
        min_confidence: Points strictly below this confidence abstain.
        max_jsd: Points strictly above this JSD abstain.
        unclassified_code: ASPRS code assigned to abstained points (default 1).

    Returns:
        Tuple of `(resolved_labels, abstained_mask)`.
    """
    lbl = np.asarray(labels, dtype=np.uint8).copy()
    conf = np.asarray(confidence, dtype=np.float32)
    dis = np.asarray(jsd, dtype=np.float32)

    if not (lbl.ndim == conf.ndim == dis.ndim == 1):
        raise ValueError("labels, confidence, and jsd must all be 1D arrays")
    if not (lbl.shape[0] == conf.shape[0] == dis.shape[0]):
        raise ValueError(
            f"Length mismatch: labels={lbl.shape[0]}, confidence={conf.shape[0]}, jsd={dis.shape[0]}"
        )

    abstained_mask = (
        (~np.isfinite(conf))
        | (~np.isfinite(dis))
        | (conf < float(min_confidence))
        | (dis > float(max_jsd))
    )
    lbl[abstained_mask] = np.uint8(unclassified_code)
    return lbl, abstained_mask
