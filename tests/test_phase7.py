"""Phase 7 check: fences and freestanding walls (class 20), run in pipeline order.

    python -m tests.test_phase7 input.las            (NO_DALES=1 to switch the DALES voter off)
Order (as in run_v4): phases 1-5 -> car shapes + plant votes -> fences/walls -> vegetation 3/4/5 vs 1.
Writes to OUT_ROOT/<stem>/:
  phase7_overview.png   colour | top-view classes | side view
  class1_gallery_p7.png what is still class 1 after walls are taken out
  fence_segments.csv    every wall/fence segment and its decision
"""

import os
import sys

import numpy as np

from sptin_v4 import config as C
from tests.test_phase6 import class1_gallery, overview


def run_phase7(ctx):
    """Vegetation votes, fences, then the final vegetation decision. Returns the class array."""
    from sptin_v4.fence.fence_v4 import run_fences
    from sptin_v4.vegetation.veg_engine import compute_veg_scores, detect_cars, finalize_vegetation
    detect_cars(ctx)
    compute_veg_scores(ctx)
    seg = run_fences(ctx)
    finalize_vegetation(ctx)
    lab = ctx.labels.copy()
    lab[ctx.is_ground] = C.CLS_GROUND
    assert int((lab == 0).sum()) == 0, "points still undecided"
    print("phase 7: fence segments", ctx.reports.get("fence_decisions"), "| fence points", ctx.reports.get("n_fence_points"))
    print("wall-seed rules, share of raised cells passing:", ctx.reports.get("fence_seed_pass"))
    share = {c: float(np.mean(lab == c)) for c in (1, 2, 3, 4, 5, 6, 20)}
    print("class shares: " + "  ".join(f"{c}:{v:.1%}" for c, v in share.items()))
    if len(seg):
        with __import__("pandas").option_context("display.width", 200):
            show = seg.sort_values("length_m", ascending=False).head(15)
            print(show[["length_m", "thick_m", "height_m", "roof_frac", "green_mean", "total", "decision"]].round(2).to_string())
    return lab


def main(path):
    from sptin_v4.building.edge_refine import refine_building_points
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters
    from tests.test_phase4 import run_from_ctx

    C.VEG_KEEP_CONTRIB = True
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    build_map_rasters(ctx)
    tag = ""
    if os.environ.get("NO_DALES"):
        tag = "_nodales"
    else:
        run_dales(ctx)
    run_flair(ctx)
    cands = run_from_ctx(ctx)
    ctx.labels = np.zeros(ctx.n, np.uint8)
    refine_building_points(ctx)
    lab = run_phase7(ctx)
    np.save(os.path.join(ctx.out_dir, f"classes_p7{tag}.npy"), lab)
    out = os.path.join(ctx.out_dir, f"phase7_overview{tag}.png")
    overview(ctx, lab, out)
    print("saved", out)
    class1_gallery(ctx, lab, cands, os.path.join(ctx.out_dir, f"class1_gallery_p7{tag}.png"))
    print("PHASE 7 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
