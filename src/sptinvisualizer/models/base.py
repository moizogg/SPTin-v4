"""Abstract base interface for neural model adapters (Revision 3.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EnvironmentCheckResult:
    """Result of runtime and dependency verification for a model adapter."""

    ok: bool
    device: str
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class InferenceResult:
    """Genuine full-resolution neural inference output indexed by source ordinal."""

    predictions: np.ndarray
    probabilities: np.ndarray
    logits: np.ndarray | None
    original_indices: np.ndarray
    inference_time_s: float
    peak_vram_mb: float
    metadata: dict[str, Any] = field(default_factory=dict)


class AbstractModelAdapter(ABC):
    """Contract for all neural segmentation model adapters in SPTinVisualizer v8."""

    @abstractmethod
    def verify_environment(self) -> EnvironmentCheckResult:
        """Verify runtime, GPU/CUDA, and model-specific package compatibility."""

    @abstractmethod
    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Verify and load a genuine pretrained model checkpoint."""

    @abstractmethod
    def preprocess(
        self,
        xyz: np.ndarray,
        intensity: np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run the official model preprocessing pipeline without fabricating edges."""

    @abstractmethod
    def predict(self, preprocessed_data: Any) -> InferenceResult:
        """Execute a genuine forward pass in evaluation/inference mode."""

    @abstractmethod
    def restore_full_resolution(
        self,
        superpoint_probs: np.ndarray,
        full_res_idx: np.ndarray,
        n_points: int,
    ) -> np.ndarray:
        """Restore superpoint/voxel predictions one-to-one to original points."""
