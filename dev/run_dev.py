"""Run the pipeline stages on the crop with dev stand-ins (no laspy/PDAL/DALES/FLAIR/map)."""
import logging, pickle, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent),
                str(Path(__file__).resolve().parent.parent / "src")]
from dev_context import make_context  # noqa: E402

CROP = "/home/claude/handover_raw/handover/data/ouistreham_crop_150m.las"


def stage_p2():
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.rasters import build_rasters
    ctx = make_context(CROP)
    run_ground(ctx); compute_point_features(ctx); build_rasters(ctx)
    pickle.dump(ctx, open("/home/claude/dev_out/ctx_p2.pkl", "wb"))
    return ctx


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t = time.time(); stage_p2(); print("p2 done", round(time.time() - t, 1))


def full():
    """Full pipeline on the crop with dev stand-ins; writes classes preview + overlay."""
    import numpy as np
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.run_v4 import run_pipeline
    from tools.previews import class_preview
    ctx = make_context(CROP)
    t = time.time()
    run_ground(ctx)
    cls = run_pipeline(ctx)
    class_preview(ctx, cls, f"{ctx.out_dir}/classes_preview.png")
    pickle.dump((ctx, cls), open("/home/claude/dev_out/ctx_full.pkl", "wb"))
    print("total s", round(time.time() - t, 1), ctx.timings)
    print("classes", ctx.reports["class_share"])
    print({k: ctx.reports.get(k) for k in ("n_candidates", "n_buildings", "building_rule_counts", "fence_decisions",
                                           "n_fence_points", "n_car_like", "veg_voters", "map_status", "dales_status")})
    return ctx, cls
