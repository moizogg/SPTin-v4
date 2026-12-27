"""SPTinVisualizer V4.0 orchestrator: one command turns a .las/.laz into a classified file.

Usage:
    python -m sptin_v4.run_v4 <input.las|laz> [<input2> ...]

Outputs go to ``config.OUT_ROOT/<stem>/``: ``<stem>_v4.laz``, ``run_summary.json``, CSV reports
(building candidates, uncertain buildings, fence segments) and preview PNGs.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from sptin_v4 import config as C  # noqa: E402
from sptin_v4.context import PipelineContext  # noqa: E402

logger = logging.getLogger("sptin_v4")


PROGRESS_HOOK = None   # optional callable(stage_name, "start"|"end"); set by tools/viewer_worker.py


class _Timer:
    def __init__(self, ctx: PipelineContext, name: str):
        self.ctx, self.name = ctx, name

    def __enter__(self):
        self.t = time.time()
        logger.info("[%s] ...", self.name)
        if PROGRESS_HOOK is not None:
            PROGRESS_HOOK(self.name, "start")

    def __exit__(self, *exc):
        self.ctx.timings[self.name] = round(time.time() - self.t, 1)
        logger.info("[%s] %.1f s", self.name, self.ctx.timings[self.name])
        if PROGRESS_HOOK is not None and exc[0] is None:
            PROGRESS_HOOK(self.name, "end")


def _safe(ctx: PipelineContext, name: str, fn) -> bool:
    """Run an optional voter; any exception makes it abstain instead of stopping the run."""
    try:
        return bool(fn(ctx))
    except Exception as exc:  # noqa: BLE001
        ctx.reports[f"{name}_status"] = f"failed: {type(exc).__name__}: {exc}"
        logger.warning("%s voter failed and abstains: %s", name, exc)
        return False


def run_pipeline(ctx: PipelineContext) -> np.ndarray:
    """All stages after reading + ground/HAG. Returns the final classification (uint8, length N)."""
    from sptin_v4.building.building_engine import decide_buildings
    from sptin_v4.building.candidates import find_candidates
    from sptin_v4.building.edge_refine import refine_building_points
    from sptin_v4.fence.fence_v4 import run_fences
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.finalize import assemble
    from sptin_v4.rasters import build_rasters
    from sptin_v4.vegetation.veg_engine import compute_veg_scores, detect_cars, finalize_vegetation
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters
    from tools.previews import candidates_overlay

    with _Timer(ctx, "features"):
        compute_point_features(ctx)
    with _Timer(ctx, "rasters"):
        build_rasters(ctx)
    with _Timer(ctx, "voters"):
        ctx.reports["map_ok"] = _safe(ctx, "map", build_map_rasters)
        ctx.reports["dales_ok"] = _safe(ctx, "dales", run_dales)
        ctx.reports["flair_ok"] = _safe(ctx, "flair", run_flair)
        if C.SAM3_ENABLED:
            from sptin_v4.voters.sam3_voter import run_sam3  # Phase 9 (optional)
            ctx.reports["sam3_ok"] = _safe(ctx, "sam3", run_sam3)
    with _Timer(ctx, "buildings"):
        cands = decide_buildings(ctx, find_candidates(ctx))
        refine_building_points(ctx)
    with _Timer(ctx, "vegetation_scores"):
        from sptin_v4.vegetation.shape_first import learn_shape
        learn_shape(ctx)
        detect_cars(ctx)
        compute_veg_scores(ctx)
        from sptin_v4.referee import referee_buildings
        referee_buildings(ctx, cands)
    with _Timer(ctx, "wires"):
        from sptin_v4.wires.wire_engine import detect_poles, detect_towers, detect_wires
        detect_wires(ctx)
        detect_towers(ctx)
        detect_poles(ctx)
    with _Timer(ctx, "fences"):
        from sptin_v4.cars import detect_parked_cars
        detect_parked_cars(ctx)
        run_fences(ctx)
        from sptin_v4.building.house_parts import claim_house_parts
        claim_house_parts(ctx)
        from sptin_v4.building.flat_roofs import claim_flat_parts
        claim_flat_parts(ctx)
    with _Timer(ctx, "finalize"):
        finalize_vegetation(ctx)
        from sptin_v4.cleanup import tidy_unclassified
        tidy_unclassified(ctx)
        cls = assemble(ctx)
        from sptin_v4.vegetation.crown_check import crown_fill
        cls = crown_fill(ctx, cls)
        from sptin_v4.fence.thick_objects import release_thick_objects
        cls = release_thick_objects(ctx, cls)
        from sptin_v4.vegetation.plant_proof import require_plant_proof
        cls = require_plant_proof(ctx, cls)
        from sptin_v4.building.slope_roofs import claim_slope_roofs
        cls = claim_slope_roofs(ctx, cls)
    with _Timer(ctx, "self_fuser"):
        from sptin_v4.self_fuser import apply_fuser
        cls = apply_fuser(ctx, cls)
    with _Timer(ctx, "building_model"):
        from sptin_v4.building.building_model import apply_building_model
        cls = apply_building_model(ctx, cls)
    with _Timer(ctx, "last_check"):
        from sptin_v4.building.last_check import apply_last_check
        cls = apply_last_check(ctx, cls)
    # class shares for the summary: after the last step that changes classes
    ctx.reports["class_share"] = {int(c): round(float(np.mean(cls == c)), 5) for c in C.ALLOWED_OUTPUT_CLASSES}
    if C.WRITE_DEBUG_PNGS:
        try:
            candidates_overlay(ctx, cands, os.path.join(ctx.out_dir, "buildings_overlay.png"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("overlay failed: %s", exc)
    return cls


def _write_summary(ctx: PipelineContext, extra: dict) -> None:
    def clean(v):
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    rep = {k: v for k, v in ctx.reports.items() if k != "modality_raw"}
    peak_gb = None
    try:   # VmHWM = this process's own peak (ru_maxrss would include the parent that started it)
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM"):
                    peak_gb = round(int(line.split()[1]) / 1e6, 2)
    except OSError:
        pass
    from sptin_v4.version import VERSION
    summary = {"classifier_version": VERSION, "input": ctx.in_path, "points": ctx.n, "peak_rss_gb": peak_gb, "modality": ctx.modality, "grid_res_m": ctx.grid.res,
               "timings_s": ctx.timings, **clean(rep), **clean(extra)}
    with open(os.path.join(ctx.out_dir, "run_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)


def run_v4(in_path: str) -> str:
    """Classify one file end to end. Returns the output path."""
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.io_out import verify_bit_exact, write_classified
    from tools.previews import class_preview

    t0 = time.time()
    ctx = read_las(in_path)
    with _Timer(ctx, "ground"):
        run_ground(ctx)
    cls = run_pipeline(ctx)
    from sptin_v4.building.doubts import save_doubts
    with _Timer(ctx, "doubts"):
        _safe(ctx, "doubts", lambda c: save_doubts(c, cls))
    out = os.path.join(ctx.out_dir, f"{ctx.stem}_v4.{C.OUTPUT_EXT}")
    with _Timer(ctx, "write"):
        out = write_classified(in_path, out, cls)
    print(f"Verifying {os.path.basename(out)} against the input:")
    ok = verify_bit_exact(in_path, out)
    class_preview(ctx, cls, os.path.join(ctx.out_dir, "classes_preview.png"))
    _write_summary(ctx, {"output": out, "bit_exact": ok, "total_s": round(time.time() - t0, 1)})
    print(f"{'DONE' if ok else 'DONE WITH BIT-EXACT FAILURES'}: {out} ({time.time() - t0:.0f} s)")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for p in sys.argv[1:]:
        run_v4(p)
