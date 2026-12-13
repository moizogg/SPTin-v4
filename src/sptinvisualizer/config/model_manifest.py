"""Official model provenance, checkpoint manifest, and legal-clearance metadata."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Immutable provenance record for a neural model in Revision 3.1."""

    model_id: str
    role: str
    enabled_by_default: bool
    gate_requirement: str
    repository_url: str
    release_tag: str
    hf_repo_id: str
    hf_checkpoint_path: str
    official_configs: tuple[str, ...]
    required_partition_features: tuple[str, ...]
    required_point_features: tuple[str, ...]
    native_classes: tuple[str, ...]
    license_name: str
    commercial_clearance_required: bool
    commercial_clearance_notes: str
    expected_sha256: str | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


DALES_SPT_SPEC = ModelSpec(
    model_id="dales_spt",
    role="primary_semantic_backbone",
    enabled_by_default=True,
    gate_requirement="Gate 4 / Gate 5",
    repository_url="https://github.com/drprojects/superpoint_transformer",
    release_tag="v3.1.0",
    hf_repo_id="superpoint-transformer/checkpoints",
    hf_checkpoint_path="spt/spt-2_dales.ckpt",
    official_configs=(
        "configs/datamodule/semantic/dales.yaml",
        "configs/experiment/semantic/dales_11g.yaml",
        "src/datasets/dales.py",
        "src/utils/output_semantic.py",
    ),
    required_partition_features=(
        "linearity",
        "planarity",
        "scattering",
        "elevation",
    ),
    required_point_features=(
        "intensity",
        "linearity",
        "planarity",
        "scattering",
        "verticality",
        "elevation",
    ),
    native_classes=(
        "ground",
        "vegetation",
        "cars",
        "trucks",
        "power_lines",
        "fences",
        "poles",
        "buildings",
    ),
    license_name="Code: MIT (Superpoint Transformer); Dataset/Weights: DALES Research/Non-Commercial",
    commercial_clearance_required=True,
    commercial_clearance_notes=(
        "LEGAL-CLEARANCE GATE: Pretrained weights spt/spt-2_dales.ckpt are trained on "
        "the University of Dayton DALES dataset, which is distributed for academic/research "
        "use. Commercial production deployment requires formal legal clearance or retraining "
        "from scratch on commercially licensed airborne LiDAR data."
    ),
    expected_sha256=None,
    extra_metadata={
        "nir_required": False,
        "rgb_used": False,
        "full_res_api": "full_res_semantic_pred()",
        "load_full_res_idx": True,
        "parent_level_only_classes": ["ground", "poles"],
    },
)

GRIDNET_SPEC = ModelSpec(
    model_id="gridnet_spt",
    role="deferred_powerline_specialist",
    enabled_by_default=False,
    gate_requirement="Gate 8 (Deferred until verified DALES LAS export succeeds at Gate 6)",
    repository_url="https://huggingface.co/heig-vd-geo/SPT_GridNet-HD_baseline",
    release_tag="main",
    hf_repo_id="heig-vd-geo/SPT_GridNet-HD_baseline",
    hf_checkpoint_path="",
    official_configs=("configs/datamodule/semantic/gridnet.yaml",),
    required_partition_features=(
        "linearity",
        "planarity",
        "scattering",
        "elevation",
    ),
    required_point_features=(
        "rgb",
        "hsv",
        "linearity",
        "planarity",
        "scattering",
        "verticality",
        "elevation",
    ),
    native_classes=(
        "unclassified",
        "ground",
        "vegetation",
        "buildings",
        "power_lines",
        "pylons",
    ),
    license_name="Verify upstream HEIG-VD / GridNet-HD license prior to Gate 8 integration",
    commercial_clearance_required=True,
    commercial_clearance_notes=(
        "DEFERRED GATE 8 ENTRY: Disabled by default. Must pass single-tile NVIDIA T4 "
        "VRAM/RAM/runtime feasibility, full-resolution restoration verification, and "
        "measurable conductor/pylon accuracy gain before optional integration. GridNet "
        "failure must never block or corrupt primary DALES output."
    ),
    expected_sha256=None,
    extra_metadata={
        "intensity_used": False,
        "returns_used": False,
        "scan_angle_used": False,
        "deferred_until_gate": 8,
    },
)

MODEL_MANIFEST: dict[str, ModelSpec] = {
    DALES_SPT_SPEC.model_id: DALES_SPT_SPEC,
    GRIDNET_SPEC.model_id: GRIDNET_SPEC,
}


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the ModelSpec for a registered model_id."""
    if model_id not in MODEL_MANIFEST:
        raise KeyError(
            f"Unknown model_id {model_id!r}; available: {tuple(MODEL_MANIFEST)}"
        )
    return MODEL_MANIFEST[model_id]


def list_active_models(include_deferred: bool = False) -> list[ModelSpec]:
    """Return registered models; excludes deferred Gate 8 models unless requested."""
    return [
        spec
        for spec in MODEL_MANIFEST.values()
        if include_deferred or spec.enabled_by_default
    ]


def verify_checkpoint_manifest(
    checkpoint_path: str | Path,
    model_id: str = "dales_spt",
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 and validate presence/checksum of a downloaded checkpoint."""
    spec = get_model_spec(model_id)
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint for {model_id!r} not found at {path}. "
            f"Download {spec.hf_checkpoint_path!r} from {spec.hf_repo_id!r}."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"Checkpoint file is empty (0 bytes): {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest()

    target_sha = expected_sha256 or spec.expected_sha256
    checksum_verified = target_sha is not None
    if target_sha is not None and actual_sha256.lower() != target_sha.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {target_sha}, got {actual_sha256}"
        )

    return {
        "model_id": spec.model_id,
        "release_tag": spec.release_tag,
        "hf_repo_id": spec.hf_repo_id,
        "hf_checkpoint_path": spec.hf_checkpoint_path,
        "local_path": str(path),
        "size_bytes": size_bytes,
        "sha256": actual_sha256,
        "checksum_verified": checksum_verified,
        "commercial_clearance_required": spec.commercial_clearance_required,
        "license_name": spec.license_name,
    }
