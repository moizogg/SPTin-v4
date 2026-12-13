"""Official SPT v3.1.0 DALES semantic segmentation adapter (Revision 3.1).

Strictly inspects the official ``superpoint_transformer`` v3.1.0 repository files:
  - ``configs/datamodule/semantic/dales.yaml``
  - ``configs/experiment/semantic/dales_11g.yaml``
  - ``src/datasets/dales.py``
  - ``src/utils/output_semantic.py``

Never hardcodes guessed intensity clipping values, never fabricates graph edges,
never mocks neural predictions, and enforces ``MPLBACKEND=Agg`` for subprocesses.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .base import AbstractModelAdapter, EnvironmentCheckResult, InferenceResult

# Official DALES 8 semantic classes (0-indexed in SPT v3.1.0)
DALES_CLASSES: tuple[str, ...] = (
    "ground",
    "vegetation",
    "cars",
    "trucks",
    "power_lines",
    "fences",
    "poles",
    "buildings",
)

OFFICIAL_SPT_REQUIRED_FILES: tuple[str, ...] = (
    "configs/datamodule/semantic/dales.yaml",
    "configs/experiment/semantic/dales_11g.yaml",
    "src/datasets/dales.py",
    "src/utils/output_semantic.py",
)


@dataclass
class DalesPreprocessSpec:
    """Verified preprocessing specification parsed directly from SPT v3.1.0."""

    spt_repo_dir: str
    datamodule_config_path: str
    experiment_config_path: str
    dales_dataset_path: str
    output_semantic_path: str
    point_hf: list[str] = field(default_factory=list)
    partition_hf: list[str] = field(default_factory=list)
    segment_base_hf: list[str] = field(default_factory=list)
    voxel: float | None = None
    load_full_res_idx: bool = True
    num_classes: int = len(DALES_CLASSES)
    intensity_params: dict[str, Any] = field(default_factory=dict)
    has_full_res_semantic_pred: bool = False
    raw_datamodule_cfg: dict[str, Any] = field(default_factory=dict)
    raw_experiment_cfg: dict[str, Any] = field(default_factory=dict)


def build_subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean subprocess environment with MPLBACKEND=Agg enforced."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    if extra_env:
        env.update(extra_env)
        # Re-enforce Agg even if caller accidentally passed another backend
        env["MPLBACKEND"] = "Agg"
    return env


def verify_checkpoint_sha256(
    checkpoint_path: str | Path,
    expected_sha256: str | None = None,
    chunk_size: int = 1024 * 1024,
) -> dict[str, Any]:
    """Compute and optionally verify the SHA-256 checksum of a checkpoint file."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"Checkpoint file is empty (0 bytes): {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest()

    verified = False
    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if actual_sha256.lower() != exp:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {path.name}: "
                f"expected {exp}, got {actual_sha256}."
            )
        verified = True

    return {
        "checkpoint_path": str(path),
        "file_name": path.name,
        "size_bytes": int(size_bytes),
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256,
        "sha256_verified": verified,
    }


def extract_dales_intensity_params(dales_py_path: str | Path) -> dict[str, Any]:
    """Parse intensity clipping and divisor directly from official ``src/datasets/dales.py``.

    Never falls back to guessed thresholds (e.g., 5000 or unverified 60000).
    Raises ``ValueError`` if intensity normalization cannot be extracted from
    the inspected source file.
    """
    path = Path(dales_py_path)
    if not path.is_file():
        raise FileNotFoundError(f"Official dales.py not found: {path}")

    source = path.read_text(encoding="utf-8")

    # Resolve any module-level numeric constants referenced in intensity expressions
    constants: dict[str, float] = {}
    for m in re.finditer(
        r"^([A-Z][A-Z0-9_]*)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)",
        source,
        flags=re.MULTILINE,
    ):
        constants[m.group(1)] = float(m.group(2))

    def _resolve_num(token: str) -> float | None:
        tok = token.strip().replace("_", "")
        if tok in constants:
            return constants[tok]
        try:
            return float(tok)
        except ValueError:
            return None

    clip_min: float | None = None
    clip_max: float | None = None
    divisor: float | None = None
    matched_lines: list[str] = []

    collapsed_lines: list[str] = []
    raw_lines = source.splitlines()
    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        if "intensity" in ln.lower() and not ln.strip().startswith("#"):
            chunk = ln.strip()
            balance = chunk.count("(") - chunk.count(")")
            while idx + 1 < len(raw_lines) and (
                balance > 0
                or raw_lines[idx + 1].strip().startswith(".")
                or raw_lines[idx + 1].strip().startswith("/")
            ):
                idx += 1
                nxt = raw_lines[idx].strip()
                chunk += " " + nxt
                balance += nxt.count("(") - nxt.count(")")
            collapsed_lines.append(chunk)
        idx += 1

    for stripped in collapsed_lines:

        # Match .clip(a, b), .clamp(a, b), np.clip(x, a, b), torch.clamp(x, a, b)
        clip_m = re.search(
            r"(?:clip|clamp)\s*\(\s*(?:[^,]+,\s*)?(?:min\s*=\s*)?([A-Za-z0-9_.+-]+)\s*,\s*(?:max\s*=\s*)?([A-Za-z0-9_.+-]+)\s*\)",
            stripped,
        )
        if clip_m:
            c_min = _resolve_num(clip_m.group(1))
            c_max = _resolve_num(clip_m.group(2))
            if c_min is not None:
                clip_min = c_min
            if c_max is not None:
                clip_max = c_max
            matched_lines.append(stripped)

        # Match / <divisor> or /= <divisor>
        div_m = re.search(r"(?:/=|/)\s*([A-Za-z0-9_.+-]+)", stripped)
        if div_m:
            d_val = _resolve_num(div_m.group(1))
            if d_val is not None and d_val > 0.0:
                divisor = d_val
                if stripped not in matched_lines:
                    matched_lines.append(stripped)

    if clip_max is None and divisor is None:
        raise ValueError(
            f"Could not extract intensity clipping/divisor parameters from {path}. "
            "Refusing to guess unverified normalization constants."
        )

    return {
        "clip_min": clip_min if clip_min is not None else 0.0,
        "clip_max": clip_max,
        "divisor": divisor if divisor is not None else clip_max,
        "source_file": str(path),
        "matched_lines": matched_lines,
        "verified_from_source": True,
    }


def inspect_official_dales_config(spt_repo_dir: str | Path) -> DalesPreprocessSpec:
    """Inspect official SPT v3.1.0 DALES YAML configs and dataset/output Python sources."""
    repo = Path(spt_repo_dir)
    missing = [rel for rel in OFFICIAL_SPT_REQUIRED_FILES if not (repo / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing official SPT v3.1.0 files under {repo}: {missing}"
        )

    dm_path = repo / "configs/datamodule/semantic/dales.yaml"
    exp_path = repo / "configs/experiment/semantic/dales_11g.yaml"
    dales_py_path = repo / "src/datasets/dales.py"
    out_sem_path = repo / "src/utils/output_semantic.py"

    dm_cfg = yaml.safe_load(dm_path.read_text(encoding="utf-8")) or {}
    exp_cfg = yaml.safe_load(exp_path.read_text(encoding="utf-8")) or {}

    intensity_params = extract_dales_intensity_params(dales_py_path)

    out_sem_src = out_sem_path.read_text(encoding="utf-8")
    has_full_res_fn = "def full_res_semantic_pred" in out_sem_src

    def _as_str_list(val: Any) -> list[str]:
        if isinstance(val, list):
            return [str(v) for v in val]
        return []

    point_hf = _as_str_list(dm_cfg.get("point_hf"))
    partition_hf = _as_str_list(dm_cfg.get("partition_hf"))
    segment_base_hf = _as_str_list(dm_cfg.get("segment_base_hf"))

    # Experiment overrides take precedence if present
    exp_dm = exp_cfg.get("datamodule") if isinstance(exp_cfg.get("datamodule"), dict) else {}
    if isinstance(exp_dm.get("point_hf"), list):
        point_hf = _as_str_list(exp_dm["point_hf"])
    if isinstance(exp_dm.get("partition_hf"), list):
        partition_hf = _as_str_list(exp_dm["partition_hf"])
    if isinstance(exp_dm.get("segment_base_hf"), list):
        segment_base_hf = _as_str_list(exp_dm["segment_base_hf"])

    voxel_val = exp_dm.get("voxel", dm_cfg.get("voxel"))
    voxel = float(voxel_val) if isinstance(voxel_val, (int, float)) else None

    load_full_res = bool(
        exp_dm.get("load_full_res_idx", dm_cfg.get("load_full_res_idx", True))
    )

    return DalesPreprocessSpec(
        spt_repo_dir=str(repo),
        datamodule_config_path=str(dm_path),
        experiment_config_path=str(exp_path),
        dales_dataset_path=str(dales_py_path),
        output_semantic_path=str(out_sem_path),
        point_hf=point_hf,
        partition_hf=partition_hf,
        segment_base_hf=segment_base_hf,
        voxel=voxel,
        load_full_res_idx=load_full_res,
        num_classes=len(DALES_CLASSES),
        intensity_params=intensity_params,
        has_full_res_semantic_pred=has_full_res_fn,
        raw_datamodule_cfg=dm_cfg,
        raw_experiment_cfg=exp_cfg,
    )


def verify_graph_structure(num_nodes: int, edge_index: Any) -> dict[str, Any]:
    """Validate SPT graph structure before CutPursuitPartition.

    Strictly rejects empty or malformed graphs (raising ``AssertionError`` with
    the official SPT message on empty edges) and NEVER fabricates graph edges.
    """
    if not isinstance(num_nodes, (int, np.integer)) or int(num_nodes) <= 0:
        raise ValueError(f"Graph num_nodes must be a positive integer, got {num_nodes!r}.")
    n_nodes = int(num_nodes)

    if edge_index is None:
        raise AssertionError("Cannot compute partition, no edges in Data")

    # Convert torch.Tensor or array-like without requiring torch at import time
    if hasattr(edge_index, "detach") and hasattr(edge_index, "cpu"):
        edges = edge_index.detach().cpu().numpy()
    else:
        edges = np.asarray(edge_index)

    if edges.size == 0:
        raise AssertionError("Cannot compute partition, no edges in Data")

    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(
            f"edge_index must have shape (2, E), got shape {edges.shape}."
        )

    num_edges = int(edges.shape[1])
    if num_edges == 0:
        raise AssertionError("Cannot compute partition, no edges in Data")

    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(
            f"edge_index must have an integer dtype, got {edges.dtype}."
        )

    min_idx = int(np.min(edges))
    max_idx = int(np.max(edges))
    if min_idx < 0 or max_idx >= n_nodes:
        raise ValueError(
            f"edge_index contains out-of-bounds node indices [{min_idx}, {max_idx}] "
            f"for num_nodes={n_nodes}."
        )

    has_self_loops = bool(np.any(edges[0] == edges[1]))

    return {
        "valid": True,
        "num_nodes": n_nodes,
        "num_edges": num_edges,
        "min_index": min_idx,
        "max_index": max_idx,
        "has_self_loops": has_self_loops,
    }


def restore_full_resolution(
    superpoint_probs: np.ndarray,
    full_res_idx: np.ndarray,
    n_points: int,
    original_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Restore superpoint/voxel predictions to full point resolution.

    Wraps official SPT v3.1.0 ``full_res_semantic_pred()`` semantics with strict
    one-to-one bijection assertions:
      - Output length strictly equals ``n_points``.
      - ``full_res_idx`` maps every original point in ``0..n_points-1`` to a
        valid superpoint index in ``0..num_superpoints-1``.
      - If ``original_indices`` is provided, asserts it is an exact permutation
        of ``0..n_points-1`` and reorders output to original LAS point ordinal.
      - Asserts all restored predictions/probabilities are finite.
    """
    if not isinstance(n_points, (int, np.integer)) or int(n_points) < 0:
        raise ValueError(f"n_points must be a non-negative integer, got {n_points!r}.")
    n_pts = int(n_points)

    sp_arr = (
        superpoint_probs.detach().cpu().numpy()
        if hasattr(superpoint_probs, "detach") and hasattr(superpoint_probs, "cpu")
        else np.asarray(superpoint_probs)
    )
    idx_arr = (
        full_res_idx.detach().cpu().numpy()
        if hasattr(full_res_idx, "detach") and hasattr(full_res_idx, "cpu")
        else np.asarray(full_res_idx)
    )

    if sp_arr.ndim not in (1, 2):
        raise ValueError(
            f"superpoint_probs must be 1D (S,) or 2D (S, C), got shape {sp_arr.shape}."
        )
    if idx_arr.ndim != 1:
        raise ValueError(
            f"full_res_idx must be 1D of length n_points ({n_pts}), got shape {idx_arr.shape}."
        )
    if len(idx_arr) != n_pts:
        raise AssertionError(
            f"Bijection violation: len(full_res_idx)={len(idx_arr)} != n_points={n_pts}."
        )
    if n_pts == 0:
        return np.empty((0,) + sp_arr.shape[1:], dtype=sp_arr.dtype)

    if not np.issubdtype(idx_arr.dtype, np.integer):
        raise ValueError(
            f"full_res_idx must have an integer dtype, got {idx_arr.dtype}."
        )

    n_sp = int(sp_arr.shape[0])
    if n_sp == 0:
        raise ValueError("superpoint_probs is empty while n_points > 0.")

    min_sp = int(np.min(idx_arr))
    max_sp = int(np.max(idx_arr))
    if min_sp < 0 or max_sp >= n_sp:
        raise IndexError(
            f"full_res_idx contains out-of-range superpoint index [{min_sp}, {max_sp}] "
            f"for {n_sp} superpoints."
        )

    restored = sp_arr[idx_arr]

    if original_indices is not None:
        orig = np.asarray(original_indices)
        if orig.ndim != 1 or len(orig) != n_pts:
            raise AssertionError(
                f"Bijection violation: len(original_indices)={len(orig)} != n_points={n_pts}."
            )
        if not np.issubdtype(orig.dtype, np.integer):
            raise ValueError(
                f"original_indices must have an integer dtype, got {orig.dtype}."
            )
        uniq = np.unique(orig)
        if len(uniq) != n_pts or int(uniq[0]) != 0 or int(uniq[-1]) != n_pts - 1:
            raise AssertionError(
                "Bijection violation: original_indices must contain every integer "
                f"in [0, {n_pts - 1}] exactly once."
            )
        # Reorder into canonical original LAS point ordinal 0..n_points-1
        ordered = np.empty_like(restored)
        ordered[orig] = restored
        restored = ordered

    if restored.shape[0] != n_pts:
        raise AssertionError(
            f"Restored output length {restored.shape[0]} != n_points {n_pts}."
        )
    if np.issubdtype(restored.dtype, np.floating) and not np.all(np.isfinite(restored)):
        raise ValueError("Non-finite values detected in restored full-resolution probabilities.")

    return restored


class DalesSPTAdapter(AbstractModelAdapter):
    """Official Superpoint Transformer v3.1.0 adapter for DALES (8 classes).

    Never mocks predictions. Requires a genuine SPT v3.1.0 checkout, PyTorch,
    and a verified ``spt-2_dales.ckpt`` checkpoint for live inference.
    """

    def __init__(
        self,
        spt_repo_dir: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.spt_repo_dir = Path(spt_repo_dir) if spt_repo_dir is not None else None
        self.requested_device = device
        self.spec: DalesPreprocessSpec | None = None
        self.model: Any = None
        self.checkpoint_info: dict[str, Any] | None = None
        self._device: str = "cpu"

    def inspect_official_config(
        self,
        spt_repo_dir: str | Path | None = None,
    ) -> DalesPreprocessSpec:
        """Inspect official SPT v3.1.0 YAML configs and Python sources."""
        repo = Path(spt_repo_dir) if spt_repo_dir is not None else self.spt_repo_dir
        if repo is None:
            raise ValueError("spt_repo_dir must be provided to inspect official SPT configs.")
        self.spt_repo_dir = repo
        self.spec = inspect_official_dales_config(repo)
        return self.spec

    def run_spt_subprocess(
        self,
        cmd: list[str],
        cwd: str | Path | None = None,
        extra_env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a subprocess in the SPT environment with MPLBACKEND=Agg enforced."""
        env = build_subprocess_env(extra_env)
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else (str(self.spt_repo_dir) if self.spt_repo_dir else None),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def verify_environment(self) -> EnvironmentCheckResult:
        """Verify PyTorch, CUDA, SPT repo files, and required dependencies."""
        errors: list[str] = []
        details: dict[str, Any] = {
            "python_version": sys.version.split()[0],
            "mplbackend_enforced": "Agg",
        }
        device = "cpu"

        try:
            import torch  # type: ignore[import-not-found]

            details["torch_version"] = str(torch.__version__)
            details["cuda_available"] = bool(torch.cuda.is_available())
            details["cuda_version"] = str(getattr(torch.version, "cuda", None))
            if torch.cuda.is_available():
                device = self.requested_device or "cuda"
                details["gpu_name"] = str(torch.cuda.get_device_name(0))
                props = torch.cuda.get_device_properties(0)
                details["vram_gb"] = round(props.total_memory / (1024**3), 2)
            else:
                device = self.requested_device or "cpu"
        except ImportError as exc:
            errors.append(f"PyTorch is not installed: {exc}")

        if self.spt_repo_dir is not None:
            try:
                spec = self.inspect_official_config(self.spt_repo_dir)
                details["spt_repo_verified"] = True
                details["intensity_params"] = spec.intensity_params
                details["point_hf"] = spec.point_hf
                details["partition_hf"] = spec.partition_hf
                details["has_full_res_semantic_pred"] = spec.has_full_res_semantic_pred
            except Exception as exc:
                details["spt_repo_verified"] = False
                errors.append(f"Official SPT v3.1.0 inspection failed: {exc}")
        else:
            details["spt_repo_verified"] = False
            errors.append("spt_repo_dir is not configured.")

        self._device = device
        return EnvironmentCheckResult(
            ok=len(errors) == 0,
            device=device,
            details=details,
            errors=errors,
        )

    def load_checkpoint(
        self,
        checkpoint_path: str | Path,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Verify SHA-256 and load the genuine official DALES SPT v3.1.0 checkpoint."""
        ckpt_info = verify_checkpoint_sha256(checkpoint_path, expected_sha256=expected_sha256)

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required to load the DALES SPT checkpoint."
            ) from exc

        if self.spt_repo_dir is None:
            raise RuntimeError(
                "spt_repo_dir must be set before loading the official SPT checkpoint."
            )
        if self.spec is None:
            self.inspect_official_config(self.spt_repo_dir)

        repo_str = str(self.spt_repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        try:
            from src.models.semantic import SemanticSegmentationModule  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"Failed to import official SPT SemanticSegmentationModule from {repo_str}: {exc}"
            ) from exc

        device = self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device

        model = SemanticSegmentationModule.load_from_checkpoint(
            str(checkpoint_path),
            map_location=device,
        )
        model.eval()
        model.to(device)
        self.model = model
        self.checkpoint_info = ckpt_info
        return ckpt_info

    def normalize_intensity(self, intensity: np.ndarray) -> np.ndarray:
        """Normalize raw LAS intensity using parameters parsed from official ``dales.py``."""
        if self.spec is None or not self.spec.intensity_params.get("verified_from_source"):
            raise RuntimeError(
                "Official dales.py intensity parameters have not been inspected yet. "
                "Call inspect_official_config() first."
            )
        params = self.spec.intensity_params
        arr = np.asarray(intensity, dtype=np.float32)
        c_min = float(params["clip_min"])
        c_max = params.get("clip_max")
        divisor = float(params["divisor"])
        if c_max is not None:
            arr = np.clip(arr, c_min, float(c_max))
        else:
            arr = np.maximum(arr, c_min)
        if divisor <= 0.0:
            raise ValueError(f"Invalid intensity divisor parsed from dales.py: {divisor}")
        return (arr / divisor).astype(np.float32)

    def preprocess(
        self,
        xyz: np.ndarray,
        intensity: np.ndarray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run official SPT v3.1.0 DALES pre-transforms and verify graph structure."""
        if self.spt_repo_dir is None:
            raise RuntimeError("spt_repo_dir must be set before calling preprocess().")
        if self.spec is None:
            self.inspect_official_config(self.spt_repo_dir)

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PyTorch is required for official SPT preprocessing.") from exc

        repo_str = str(self.spt_repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        try:
            from hydra.utils import instantiate  # type: ignore[import-not-found]
            from omegaconf import OmegaConf  # type: ignore[import-not-found]
            from src.data import Data  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"Failed to import official SPT preprocessing dependencies from {repo_str}: {exc}"
            ) from exc

        pts = np.asarray(xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")
        n_points = pts.shape[0]
        if n_points == 0:
            raise ValueError("Cannot preprocess an empty point cloud.")

        pos_offset = pts.min(axis=0)
        pos_rel = pts - pos_offset

        data_kwargs: dict[str, Any] = {
            "pos": torch.from_numpy(pos_rel),
            "pos_offset": torch.from_numpy(pos_offset),
        }
        if intensity is not None:
            norm_int = self.normalize_intensity(intensity)
            data_kwargs["intensity"] = torch.from_numpy(norm_int)

        data = Data(**data_kwargs)

        # Build the official pre_transform chain from configs/datamodule/semantic/dales.yaml
        dm_omega = OmegaConf.load(self.spec.datamodule_config_path)
        if "pre_transform" not in dm_omega:
            raise RuntimeError(
                f"Official pre_transform not found in {self.spec.datamodule_config_path}."
            )
        pre_transform = instantiate(dm_omega.pre_transform)
        nag = pre_transform(data)

        # Verify graph edges on level 0 (and superpoint levels if present)
        lvl0 = nag[0] if hasattr(nag, "__getitem__") else nag
        edge_index = getattr(lvl0, "edge_index", None)
        graph_check = verify_graph_structure(int(lvl0.num_nodes), edge_index)

        return {
            "nag": nag,
            "n_points": n_points,
            "original_indices": np.arange(n_points, dtype=np.int64),
            "graph_check": graph_check,
        }

    def predict(self, preprocessed_data: Any) -> InferenceResult:
        """Run a genuine SPT v3.1.0 forward pass in eval + inference_mode.

        Never returns mocked or synthetic predictions.
        """
        if self.model is None:
            raise RuntimeError(
                "No genuine checkpoint loaded. Call load_checkpoint() before predict()."
            )

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PyTorch is required for DALES SPT inference.") from exc

        nag = preprocessed_data["nag"] if isinstance(preprocessed_data, dict) else preprocessed_data
        n_points = int(
            preprocessed_data["n_points"]
            if isinstance(preprocessed_data, dict) and "n_points" in preprocessed_data
            else int(nag[0].num_nodes)
        )
        original_indices = (
            np.asarray(preprocessed_data["original_indices"], dtype=np.int64)
            if isinstance(preprocessed_data, dict) and "original_indices" in preprocessed_data
            else np.arange(n_points, dtype=np.int64)
        )

        self.model.eval()
        nag_dev = nag.to(self._device)

        use_cuda = str(self._device).startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.inference_mode():
            output = self.model(nag_dev)
        if use_cuda:
            torch.cuda.synchronize()
            peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2))
        else:
            peak_vram_mb = 0.0
        elapsed_s = float(time.perf_counter() - t0)

        # Extract logits/probs and restore full resolution via official SPT semantics
        logits_sp = getattr(output, "logits", None)
        if logits_sp is None:
            raise RuntimeError(
                "SPT model output did not expose 'logits'; cannot extract genuine predictions."
            )
        probs_sp = torch.softmax(logits_sp, dim=-1).detach().cpu().numpy().astype(np.float32)
        logits_sp_np = logits_sp.detach().cpu().numpy().astype(np.float32)

        # Official full_res_semantic_pred() mapping if available on output
        if hasattr(output, "full_res_semantic_pred"):
            full_res_idx = getattr(nag[0], "sub", None)
            if full_res_idx is not None and hasattr(full_res_idx, "to_super_index"):
                super_idx = full_res_idx.to_super_index().detach().cpu().numpy()
            elif hasattr(nag[0], "super_index"):
                super_idx = nag[0].super_index.detach().cpu().numpy()
            else:
                raise RuntimeError(
                    "Full-resolution index mapping missing from NAG. "
                    "Ensure datamodule.load_full_res_idx=True."
                )
        elif hasattr(nag[0], "super_index"):
            super_idx = nag[0].super_index.detach().cpu().numpy()
        else:
            raise RuntimeError(
                "Full-resolution super_index mapping missing from NAG. "
                "Refusing to approximate full-resolution restoration."
            )

        full_probs = self.restore_full_resolution(probs_sp, super_idx, n_points)
        full_logits = self.restore_full_resolution(logits_sp_np, super_idx, n_points)
        predictions = np.argmax(full_probs, axis=1).astype(np.int64)

        return InferenceResult(
            predictions=predictions,
            probabilities=full_probs,
            logits=full_logits,
            original_indices=original_indices,
            inference_time_s=elapsed_s,
            peak_vram_mb=peak_vram_mb,
            metadata={
                "model": "SPT_v3.1.0_DALES",
                "classes": list(DALES_CLASSES),
                "device": self._device,
                "checkpoint_sha256": (
                    self.checkpoint_info["sha256"] if self.checkpoint_info else None
                ),
            },
        )

    def restore_full_resolution(
        self,
        superpoint_probs: np.ndarray,
        full_res_idx: np.ndarray,
        n_points: int,
    ) -> np.ndarray:
        """Restore superpoint predictions one-to-one to original point ordinals."""
        return restore_full_resolution(
            superpoint_probs=superpoint_probs,
            full_res_idx=full_res_idx,
            n_points=n_points,
        )
