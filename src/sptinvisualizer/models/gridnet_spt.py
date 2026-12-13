"""Gate 8 optional electrical specialist: heig-vd-geo/SPT_GridNet-HD_baseline adapter.

Implements the approved Revision 3.1 Gate 8 protocol:
- Uses official GridNet-HD features: RGB + HSV + local geometry (intensity is commented out
  in configs/datamodule/semantic/gridnet.yaml; returns and scan angle are NOT model inputs).
- Runs a single-tile T4 VRAM/runtime feasibility gate before full-cloud inference.
- Contributes ONLY its validated electrical infrastructure classes (Pylon, Conductor cable,
  Structural/Guard cable, Insulator) plus optional Road evidence — never overwriting DALES's
  stronger Ground, Water, or Building predictions.
- Any failure degrades gracefully to the primary DALES output without data loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GRIDNET_HF_REPO = "heig-vd-geo/SPT_GridNet-HD_baseline"
GRIDNET_CLASSES = (
    "pylon",               # 0 -> ASPRS 15 (Transmission Tower, asset_type=1)
    "conductor_cable",     # 1 -> ASPRS 14 (Wire Conductor)
    "structural_cable",    # 2 -> ASPRS 13 (Wire Guard)
    "insulator",           # 3 -> ASPRS 16 (Wire-Structure Connector)
    "high_vegetation",     # 4
    "low_vegetation",      # 5
    "herbaceous_veg",      # 6
    "rock_gravel_soil",    # 7 (weak - do not override DALES)
    "impervious_road",     # 8 -> optional ASPRS 11 (Road) evidence
    "water",               # 9 (weak 3.69% IoU - NEVER use)
    "building",            # 10 (weaker than DALES - NEVER use)
)

GRIDNET_ELECTRICAL_INDICES = {
    "pylon": 0,
    "conductor_cable": 1,
    "structural_cable": 2,
    "insulator": 3,
}


@dataclass(frozen=True)
class GridNetTileGateResult:
    """Single-tile T4 VRAM & runtime feasibility gate outcome."""

    passed: bool
    tile_points: int
    elapsed_seconds: float
    peak_vram_gb: float
    reason: str
    checkpoint_path: str | None = None
    experiment_name: str | None = None


@dataclass
class GridNetElectricalEvidence:
    """Electrical-only probabilities extracted from GridNet-HD (N,)."""

    pylon_prob: np.ndarray
    conductor_prob: np.ndarray
    guard_wire_prob: np.ndarray
    insulator_prob: np.ndarray
    road_prob: np.ndarray | None = None
    raw_probs: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_rgb_for_gridnet(
    red: np.ndarray | None,
    green: np.ndarray | None,
    blue: np.ndarray | None,
) -> np.ndarray:
    """Normalize 8-bit or 16-bit LAS RGB to float32 in [0, 1] without mutating source arrays."""
    if red is None or green is None or blue is None:
        raise ValueError(
            "GridNet-HD requires RGB features (configs/datamodule/semantic/gridnet.yaml), "
            "but input LAS has no RGB channels."
        )
    rgb = np.column_stack([
        np.asarray(red, dtype=np.float32),
        np.asarray(green, dtype=np.float32),
        np.asarray(blue, dtype=np.float32),
    ])
    max_val = float(np.nanmax(rgb)) if rgb.size > 0 else 0.0
    if max_val > 255.0:
        rgb = np.clip(rgb / 65535.0, 0.0, 1.0)
    elif max_val > 1.0:
        rgb = np.clip(rgb / 255.0, 0.0, 1.0)
    else:
        rgb = np.clip(rgb, 0.0, 1.0)
    return rgb.astype(np.float32)


def extract_gridnet_electrical_evidence(
    gridnet_probs: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> GridNetElectricalEvidence:
    """Extract strictly electrical (and optional road) channels from GridNet-HD probabilities.

    Never exposes GridNet's weak terrain (7), water (9), or building (10) classes to override DALES.
    """
    probs = np.asarray(gridnet_probs, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] < 4:
        raise ValueError(f"Expected GridNet probabilities of shape (N, >=4), got {probs.shape}.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("GridNet probabilities contain non-finite values.")

    road_prob = probs[:, 8].copy() if probs.shape[1] >= 9 else None
    return GridNetElectricalEvidence(
        pylon_prob=probs[:, 0].copy(),
        conductor_prob=probs[:, 1].copy(),
        guard_wire_prob=probs[:, 2].copy(),
        insulator_prob=probs[:, 3].copy(),
        road_prob=road_prob,
        raw_probs=probs,
        metadata=dict(metadata or {}),
    )


def discover_gridnet_artifacts(repo_dir: str | Path) -> dict[str, Any]:
    """Locate the GridNet-HD checkpoint and semantic experiment config inside the cloned HF repo."""
    repo = Path(repo_dir)
    if not repo.exists():
        raise FileNotFoundError(f"GridNet repo directory not found: {repo}")

    ckpts = sorted(repo.rglob("*.ckpt"))
    exp_yamls = sorted((repo / "configs" / "experiment" / "semantic").glob("*gridnet*.yaml")) if (repo / "configs" / "experiment" / "semantic").exists() else []
    dm_yamls = sorted((repo / "configs" / "datamodule" / "semantic").glob("*gridnet*.yaml")) if (repo / "configs" / "datamodule" / "semantic").exists() else []

    return {
        "repo_dir": str(repo),
        "checkpoints": [str(p) for p in ckpts],
        "selected_checkpoint": str(ckpts[0]) if ckpts else None,
        "experiment_yamls": [str(p) for p in exp_yamls],
        "selected_experiment": f"semantic/{exp_yamls[0].stem}" if exp_yamls else None,
        "datamodule_yamls": [str(p) for p in dm_yamls],
    }
