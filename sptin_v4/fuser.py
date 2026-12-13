# sptin_v4/fuser.py
"""Log-odds scoring, linear ramps, evidence fusion, and uncertainty flagging."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import numpy as np

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")


def logit(p: np.ndarray) -> np.ndarray:
    """Convert probabilities to clipped log-odds scores.

    Args:
        p: Probability array of arbitrary shape ``(...)`` in ``[0, 1]`` (unitless).
            NaN entries are preserved as NaN.

    Returns:
        Float32 array of the same shape as ``p`` containing
        ``clip(ln(p_c / (1 - p_c)), -C.SCORE_CLIP, C.SCORE_CLIP)``, where
        ``p_c = clip(p, C.PROB_EPS, 1 - C.PROB_EPS)``.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    nan_mask = np.isnan(p_arr)
    p_safe = np.where(nan_mask, 0.5, p_arr)
    p_clipped = np.clip(p_safe, C.PROB_EPS, 1.0 - C.PROB_EPS)
    scores = np.log(p_clipped / (1.0 - p_clipped))
    out = np.clip(scores, -C.SCORE_CLIP, C.SCORE_CLIP).astype(np.float32)
    out[nan_mask] = np.nan
    return out


def ramp(
    x: np.ndarray,
    spec: tuple[float, float, float, float] | None,
) -> np.ndarray | None:
    """Map measurements to log-odds scores via a piecewise-linear clamped ramp.

    Args:
        x: Measurement array of arbitrary shape ``(...)`` (units match ``spec``).
            NaN entries are preserved as NaN.
        spec: Tuple ``(x0, x1, s0, s1)`` with ``x0 < x1``, returning ``s0`` for
            ``x <= x0``, ``s1`` for ``x >= x1``, and linearly interpolating in
            between; or ``None`` to abstain.

    Returns:
        Float32 array of the same shape as ``x``, or ``None`` if ``spec is None``.
    """
    if spec is None:
        return None
    x0, x1, s0, s1 = spec
    if x1 <= x0:
        raise ValueError(f"Ramp requires x0 < x1, got x0={x0}, x1={x1}")

    x_arr = np.asarray(x, dtype=np.float64)
    nan_mask = np.isnan(x_arr)
    x_safe = np.where(nan_mask, x0, x_arr)
    t = np.clip((x_safe - x0) / (x1 - x0), 0.0, 1.0)
    out = (s0 + t * (s1 - s0)).astype(np.float32)
    out[nan_mask] = np.nan
    return out


def weights_for(
    table: Mapping[str, Mapping[str, float]],
    modality: str,
) -> dict[str, float]:
    """Select per-voter fusion weights for a given sensing modality.

    Args:
        table: Nested mapping ``voter_name -> {modality -> weight}`` from ``config.py``.
        modality: Modality name, must be one of ``C.MODALITIES``.

    Returns:
        Dict mapping each voter name to its float weight for ``modality``.
    """
    if modality not in C.MODALITIES:
        raise ValueError(f"Unknown modality {modality!r}; expected one of {C.MODALITIES}")
    return {name: float(per_mod[modality]) for name, per_mod in table.items()}


def fuse(
    scores: Mapping[str, np.ndarray | None],
    weights: Mapping[str, float],
    prior: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Combine independent voter log-odds scores with a prior.

    Args:
        scores: Mapping ``voter_name -> float32 array of shape (...) or None``.
            Voters with ``None`` abstain and are omitted from ``contrib``.
            NaN entries inside an array contribute ``0.0`` for those elements.
        weights: Mapping ``voter_name -> float`` weight.
        prior: Scalar log-odds prior added to every element.

    Returns:
        Tuple ``(total, contrib)`` where ``total`` is a float32 array of the
        common score shape ``(...)`` and ``contrib`` maps each participating
        voter name to its weighted float32 contribution array of shape ``(...)``.
    """
    contrib: dict[str, np.ndarray] = {}
    shape: tuple[int, ...] | None = None

    for name, score in scores.items():
        if score is None:
            continue
        s_arr = np.asarray(score, dtype=np.float32)
        if shape is None:
            shape = s_arr.shape
        elif s_arr.shape != shape:
            raise ValueError(f"Voter {name!r} has shape {s_arr.shape}, expected {shape}")
        w = np.float32(weights[name])
        contrib[name] = (w * np.nan_to_num(s_arr, nan=0.0)).astype(np.float32)

    if shape is None:
        raise ValueError("All voters abstained (all scores are None); cannot infer output shape")

    total = np.full(shape, np.float32(prior), dtype=np.float32)
    for c_arr in contrib.values():
        total = total + c_arr
    return total.astype(np.float32), contrib


def flag_uncertain(
    total: np.ndarray,
    contrib: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Flag elements with low total confidence or strong inter-voter conflict.

    Args:
        total: Fused float32 log-odds array of shape ``(...)``.
        contrib: Mapping ``voter_name -> weighted contribution array of shape (...)``.

    Returns:
        Boolean array of shape ``(...)`` that is True where
        ``|total| < C.UNCERTAIN_ABS_TOTAL`` or where at least one voter
        contributes ``>= C.CONFLICT_SCORE`` while another contributes
        ``<= -C.CONFLICT_SCORE``.
    """
    total_arr = np.asarray(total, dtype=np.float32)
    uncertain = np.abs(total_arr) < C.UNCERTAIN_ABS_TOTAL

    if contrib:
        has_pos = np.zeros(total_arr.shape, dtype=bool)
        has_neg = np.zeros(total_arr.shape, dtype=bool)
        for c_arr in contrib.values():
            arr = np.asarray(c_arr, dtype=np.float32)
            has_pos |= arr >= C.CONFLICT_SCORE
            has_neg |= arr <= -C.CONFLICT_SCORE
        uncertain |= has_pos & has_neg

    return uncertain
