"""Pipeline stage definitions, SHA-256 cache keys, and .npz/.json sidecar I/O.

Every cached intermediate array sidecar is indexed by original LAS point
ordinal and paired with a JSON metadata sidecar storing the input SHA-256,
configuration hash, model hash, and output shapes so stale caches are never
reused when inputs or configs change.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]


@dataclass(frozen=True)
class PipelineStage:
    """Declarative specification for a single idempotent pipeline stage."""

    name: str
    description: str
    depends_on: Tuple[str, ...] = ()
    version: str = "1.0"


DEFAULT_STAGES: Tuple[PipelineStage, ...] = (
    PipelineStage("input_inspection", "Inspect source LAS header and compute SHA-256"),
    PipelineStage("ground_hag", "Run anomaly flags, SMRF/CSF ground filtering, DTM, and HAG", depends_on=("input_inspection",)),
    PipelineStage("pca_features", "Compute local geometric PCA features", depends_on=("ground_hag",)),
    PipelineStage("dales_inference", "Run official DALES SPT v3.1.0 neural inference", depends_on=("input_inspection",)),
    PipelineStage("full_res_restoration", "Restore full-resolution DALES predictions by original point ordinal", depends_on=("dales_inference",)),
    PipelineStage("geometry_refinement", "Extract building roofs and vertical support structures", depends_on=("ground_hag", "pca_features", "full_res_restoration")),
    PipelineStage("wire_extraction", "Run two-pass overhead wire extraction and 3D catenary RANSAC", depends_on=("ground_hag", "pca_features", "geometry_refinement")),
    PipelineStage("fusion_resolution", "Resolve unified hierarchical ASPRS classification and Extra Bytes", depends_on=("ground_hag", "full_res_restoration", "geometry_refinement", "wire_extraction")),
    PipelineStage("las_export", "Export point-preserving LAS 1.4 output with Extra Bytes", depends_on=("fusion_resolution",)),
    PipelineStage("post_export_verification", "Reopen exported LAS and verify point preservation", depends_on=("las_export",)),
)


@dataclass
class StageArtifact:
    """Loaded or produced outputs of a pipeline stage."""

    stage_name: str
    cache_key: str
    n_points: Optional[int]
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = ""


def _canonical_json_bytes(obj: Any) -> bytes:
    def _default(x: Any) -> Any:
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(f"Unsupported type for cache key serialization: {type(x).__name__}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")


def compute_stage_cache_key(
    stage_name: str,
    input_sha256: str,
    config_dict: Optional[Mapping[str, Any]] = None,
    upstream_keys: Optional[Mapping[str, str]] = None,
    model_sha256: Optional[str] = None,
    stage_version: str = "1.0",
) -> str:
    """Compute a deterministic SHA-256 cache key for a pipeline stage."""
    payload = {
        "stage_name": str(stage_name),
        "stage_version": str(stage_version),
        "input_sha256": str(input_sha256),
        "model_sha256": str(model_sha256) if model_sha256 is not None else None,
        "config": dict(config_dict) if config_dict is not None else {},
        "upstream_keys": dict(sorted((upstream_keys or {}).items())),
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def sidecar_paths(cache_dir: PathLike, stage_name: str) -> Tuple[Path, Path]:
    """Return `(npz_path, json_path)` for a given stage inside `cache_dir`."""
    base = Path(cache_dir)
    return base / f"{stage_name}.npz", base / f"{stage_name}.json"


def save_stage_sidecar(
    cache_dir: PathLike,
    stage_name: str,
    cache_key: str,
    arrays: Optional[Mapping[str, np.ndarray]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    n_points: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Atomically save stage arrays (`.npz`) and metadata (`.json`) indexed by point ordinal.

    If `n_points` is provided and `"original_index"` is not already in `arrays`,
    stores `original_index = np.arange(n_points, dtype=np.int64)` in the `.npz`
    file so every sidecar explicitly carries original LAS point ordinals.
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    npz_path, json_path = sidecar_paths(cache_root, stage_name)

    arr_dict: Dict[str, np.ndarray] = {}
    if arrays is not None:
        for k, v in arrays.items():
            arr_dict[str(k)] = np.asarray(v)

    if n_points is not None:
        if "original_index" not in arr_dict:
            arr_dict["original_index"] = np.arange(int(n_points), dtype=np.int64)
        elif arr_dict["original_index"].shape[0] != int(n_points):
            raise ValueError(
                f"Stage '{stage_name}': original_index length {arr_dict['original_index'].shape[0]} "
                f"!= n_points {n_points}"
            )

    # Atomic write for .npz (np.savez_compressed appends .npz if suffix differs, so write via file handle)
    tmp_npz = cache_root / f".{stage_name}.npz.tmp"
    with open(tmp_npz, "wb") as f_npz:
        np.savez_compressed(f_npz, **arr_dict)
    tmp_npz.replace(npz_path)

    created_at = dt.datetime.now(dt.timezone.utc).isoformat()
    array_shapes = {k: list(v.shape) for k, v in arr_dict.items()}
    array_dtypes = {k: str(v.dtype) for k, v in arr_dict.items()}
    meta_payload = {
        "stage_name": str(stage_name),
        "cache_key": str(cache_key),
        "n_points": int(n_points) if n_points is not None else None,
        "created_at_utc": created_at,
        "array_shapes": array_shapes,
        "array_dtypes": array_dtypes,
        "metadata": dict(metadata) if metadata is not None else {},
    }

    tmp_json = cache_root / f".{stage_name}.json.tmp"
    tmp_json.write_text(
        json.dumps(meta_payload, indent=2, default=lambda x: str(x) if isinstance(x, Path) else float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x.tolist() if isinstance(x, np.ndarray) else str(x))
        + "\n",
        encoding="utf-8",
    )
    tmp_json.replace(json_path)

    return npz_path, json_path


def load_stage_sidecar(
    cache_dir: PathLike,
    stage_name: str,
    expected_cache_key: Optional[str] = None,
    expected_n_points: Optional[int] = None,
) -> Optional[StageArtifact]:
    """Load and validate a cached stage sidecar; returns None on cache miss or mismatch."""
    npz_path, json_path = sidecar_paths(cache_dir, stage_name)
    if not (npz_path.is_file() and json_path.is_file()):
        return None

    try:
        meta_doc = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    stored_key = meta_doc.get("cache_key")
    if expected_cache_key is not None and stored_key != expected_cache_key:
        return None

    stored_n = meta_doc.get("n_points")
    if expected_n_points is not None and stored_n is not None and int(stored_n) != int(expected_n_points):
        return None

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            loaded_arrays = {k: data[k] for k in data.files}
    except Exception:
        return None

    if expected_n_points is not None and "original_index" in loaded_arrays:
        if loaded_arrays["original_index"].shape[0] != int(expected_n_points):
            return None

    return StageArtifact(
        stage_name=str(meta_doc.get("stage_name", stage_name)),
        cache_key=str(stored_key),
        n_points=int(stored_n) if stored_n is not None else None,
        arrays=loaded_arrays,
        metadata=dict(meta_doc.get("metadata", {})),
        created_at_utc=str(meta_doc.get("created_at_utc", "")),
    )


def is_stage_cached(
    cache_dir: PathLike,
    stage_name: str,
    expected_cache_key: str,
    expected_n_points: Optional[int] = None,
) -> bool:
    """Fast check whether a valid, matching `.json` + `.npz` cache exists for a stage."""
    npz_path, json_path = sidecar_paths(cache_dir, stage_name)
    if not (npz_path.is_file() and json_path.is_file()):
        return False
    try:
        meta_doc = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta_doc.get("cache_key") != expected_cache_key:
        return False
    if expected_n_points is not None and meta_doc.get("n_points") is not None:
        if int(meta_doc["n_points"]) != int(expected_n_points):
            return False
    return True
