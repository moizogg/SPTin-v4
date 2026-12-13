"""Idempotent, resumable PipelineRunner tolerating Colab runtime restarts (Revision 3.1).

Each stage's cache key binds the original input SHA-256, stage configuration,
optional model checkpoint SHA-256, and upstream stage cache keys. After a
Colab disconnect, re-instantiating `PipelineRunner` with the same Drive
`cache_dir` resumes automatically from the last validated stage without
re-running completed stages or silently reusing stale caches.
"""

from __future__ import annotations

import datetime as dt
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..validation.reports import write_execution_manifest
from .stages import (
    PipelineStage,
    StageArtifact,
    compute_stage_cache_key,
    is_stage_cached,
    load_stage_sidecar,
    save_stage_sidecar,
)

PathLike = Union[str, Path]
StageCallable = Callable[[Dict[str, Any]], Tuple[Dict[str, np.ndarray], Dict[str, Any]]]
HookCallable = Callable[[Dict[str, Any]], None]


@dataclass
class StageStatus:
    """Execution status record for a single pipeline stage."""

    stage_name: str
    status: str  # "cached" | "executed" | "failed" | "skipped"
    cache_key: str
    elapsed_s: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "status": self.status,
            "cache_key": self.cache_key,
            "elapsed_s": round(self.elapsed_s, 4),
            "error": self.error,
            "metadata": self.metadata,
        }


@dataclass
class _RegisteredStage:
    stage: PipelineStage
    fn: StageCallable
    precondition: Optional[HookCallable] = None
    postcondition: Optional[Callable[[StageArtifact, Dict[str, Any]], None]] = None


class PipelineRunner:
    """Idempotent, resumable stage runner with atomic Drive-safe sidecar caching."""

    def __init__(
        self,
        cache_dir: PathLike,
        reports_dir: PathLike,
        input_sha256: str,
        config: Optional[Mapping[str, Any]] = None,
        n_points: Optional[int] = None,
        model_sha256: Optional[str] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.reports_dir = Path(reports_dir)
        self.input_sha256 = str(input_sha256)
        self.config: Dict[str, Any] = dict(config) if config is not None else {}
        self.n_points = int(n_points) if n_points is not None else None
        self.model_sha256 = str(model_sha256) if model_sha256 is not None else None

        self._registry: Dict[str, _RegisteredStage] = {}
        self._order: list[str] = []
        self.artifacts: Dict[str, StageArtifact] = {}
        self.statuses: Dict[str, StageStatus] = {}
        self._started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()

    def register_stage(
        self,
        stage: PipelineStage,
        fn: StageCallable,
        precondition: Optional[HookCallable] = None,
        postcondition: Optional[Callable[[StageArtifact, Dict[str, Any]], None]] = None,
    ) -> None:
        """Register a pipeline stage and its callable `(context) -> (arrays, metadata)`."""
        if stage.name not in self._registry:
            self._order.append(stage.name)
        self._registry[stage.name] = _RegisteredStage(
            stage=stage,
            fn=fn,
            precondition=precondition,
            postcondition=postcondition,
        )

    def _stage_config(self, stage_name: str) -> Dict[str, Any]:
        stage_cfg = self.config.get(stage_name)
        if isinstance(stage_cfg, Mapping):
            return dict(stage_cfg)
        return dict(self.config)

    def get_cache_key(self, stage_name: str) -> str:
        """Compute deterministic SHA-256 cache key including all upstream dependencies."""
        if stage_name not in self._registry:
            raise KeyError(f"Unregistered stage: {stage_name}")
        reg = self._registry[stage_name]
        upstream_keys = {dep: self.get_cache_key(dep) for dep in reg.stage.depends_on}
        return compute_stage_cache_key(
            stage_name=stage_name,
            input_sha256=self.input_sha256,
            config_dict=self._stage_config(stage_name),
            upstream_keys=upstream_keys,
            model_sha256=self.model_sha256,
            stage_version=reg.stage.version,
        )

    def resume_status(self) -> Dict[str, Dict[str, Any]]:
        """Inspect which registered stages already have valid caches for resume."""
        status_map: Dict[str, Dict[str, Any]] = {}
        for name in self._order:
            key = self.get_cache_key(name)
            cached = is_stage_cached(self.cache_dir, name, key, expected_n_points=self.n_points)
            status_map[name] = {
                "cached": cached,
                "cache_key": key,
                "depends_on": list(self._registry[name].stage.depends_on),
            }
        return status_map

    def run_stage(
        self,
        stage_name: str,
        force: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> StageArtifact:
        """Execute or resume a single registered stage idempotently.

        Never suppresses exceptions: failures are recorded in the manifest and
        re-raised immediately.
        """
        if stage_name not in self._registry:
            raise KeyError(f"Unregistered stage: {stage_name}")

        reg = self._registry[stage_name]
        ctx: Dict[str, Any] = dict(context) if context is not None else {}

        # Ensure upstream dependencies are loaded in context
        for dep in reg.stage.depends_on:
            if dep not in self.artifacts:
                dep_key = self.get_cache_key(dep)
                dep_art = load_stage_sidecar(
                    self.cache_dir, dep, expected_cache_key=dep_key, expected_n_points=self.n_points
                )
                if dep_art is None:
                    raise RuntimeError(
                        f"Stage '{stage_name}' requires upstream stage '{dep}', which is not "
                        f"loaded or cached for key {dep_key[:12]}..."
                    )
                self.artifacts[dep] = dep_art
        ctx["artifacts"] = dict(self.artifacts)
        ctx["config"] = self._stage_config(stage_name)
        ctx["n_points"] = self.n_points

        cache_key = self.get_cache_key(stage_name)
        t0 = time.perf_counter()

        # Resume from valid cache unless forced
        if not force:
            cached = load_stage_sidecar(
                self.cache_dir,
                stage_name,
                expected_cache_key=cache_key,
                expected_n_points=self.n_points,
            )
            if cached is not None:
                elapsed = time.perf_counter() - t0
                self.artifacts[stage_name] = cached
                self.statuses[stage_name] = StageStatus(
                    stage_name=stage_name,
                    status="cached",
                    cache_key=cache_key,
                    elapsed_s=elapsed,
                    metadata=cached.metadata,
                )
                return cached

        try:
            if reg.precondition is not None:
                reg.precondition(ctx)

            result = reg.fn(ctx)
            if not isinstance(result, tuple) or len(result) != 2:
                raise TypeError(
                    f"Stage '{stage_name}' callable must return (arrays_dict, metadata_dict)"
                )
            arrays, metadata = result

            # Update n_points if discovered by an early stage (e.g., input_inspection)
            stage_n_points = self.n_points
            if stage_n_points is None and isinstance(metadata, Mapping) and "n_points" in metadata:
                stage_n_points = int(metadata["n_points"])
                self.n_points = stage_n_points

            save_stage_sidecar(
                self.cache_dir,
                stage_name=stage_name,
                cache_key=cache_key,
                arrays=arrays,
                metadata=metadata,
                n_points=stage_n_points,
            )
            artifact = StageArtifact(
                stage_name=stage_name,
                cache_key=cache_key,
                n_points=stage_n_points,
                arrays={k: np.asarray(v) for k, v in (arrays or {}).items()},
                metadata=dict(metadata) if metadata is not None else {},
                created_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            )

            if reg.postcondition is not None:
                reg.postcondition(artifact, ctx)

            elapsed = time.perf_counter() - t0
            self.artifacts[stage_name] = artifact
            self.statuses[stage_name] = StageStatus(
                stage_name=stage_name,
                status="executed",
                cache_key=cache_key,
                elapsed_s=elapsed,
                metadata=artifact.metadata,
            )
            self.export_manifest()
            return artifact

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.statuses[stage_name] = StageStatus(
                stage_name=stage_name,
                status="failed",
                cache_key=cache_key,
                elapsed_s=elapsed,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"traceback": traceback.format_exc()},
            )
            self.export_manifest()
            raise

    def run_all(
        self,
        stage_names: Optional[Sequence[str]] = None,
        force: bool = False,
        initial_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, StageArtifact]:
        """Run or resume all specified stages (or all registered stages in order)."""
        targets = list(stage_names) if stage_names is not None else list(self._order)
        ctx = dict(initial_context) if initial_context is not None else {}
        for name in targets:
            self.run_stage(name, force=force, context=ctx)
        self.export_manifest()
        return dict(self.artifacts)

    def export_manifest(self) -> Path:
        """Write current `execution_manifest.json` (and `.md`) to `reports_dir`."""
        manifest = {
            "started_at_utc": self._started_at_utc,
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "input_sha256": self.input_sha256,
            "model_sha256": self.model_sha256,
            "n_points": self.n_points,
            "cache_dir": str(self.cache_dir),
            "stages": [
                self.statuses[name].to_dict()
                for name in self._order
                if name in self.statuses
            ],
        }
        paths = write_execution_manifest(manifest, self.reports_dir, write_markdown=True)
        return paths["json"]
