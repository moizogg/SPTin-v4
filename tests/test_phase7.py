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


def fence_debug_picture(ctx, lab, out):
    """Wall centre lines coloured by the rule that dropped them, over the colour image."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from scipy import ndimage
    dbg = ctx.rasters.get("fence_debug")
    if dbg is None:
        return
    cols = {1: (1, 1, 0), 2: (1, 0, 0), 3: (1, 0.55, 0), 4: (0, 0.6, 1), 5: (0.7, 0, 1), 6: (0, 1, 1)}
    names = {1: "kept (wall)", 2: "too thick", 3: "too short", 4: "not straight", 5: "uneven top", 6: "no ground below"}
    base = ctx.rasters["rgb"].astype(float) / 255 if "rgb" in ctx.rasters else np.dstack([ctx.rasters["hillshade"]] * 3)
    img = base * 0.55
    for k, c in cols.items():
        m = ndimage.binary_dilation(dbg == k)
        img[m] = c
    H, W = dbg.shape
    fig, ax = plt.subplots(figsize=(16, 16 * H / W))
    ax.imshow(img, origin="lower")
    ax.legend(handles=[Patch(color=cols[k], label=names[k]) for k in cols], loc="lower right", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)
    cnt = {names[k]: int((dbg == k).sum()) for k in cols}
    print("wall centre-line cells by reason:", cnt)
    print("saved", out)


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
    from tests.p5_cache import context_after_phase5
    C.VEG_KEEP_CONTRIB = True
    tag = "_nodales" if os.environ.get("NO_DALES") else ""
    ctx, cands = context_after_phase5(path, tag)
    lab = run_phase7(ctx)
    np.save(os.path.join(ctx.out_dir, f"classes_p7{tag}.npy"), lab)
    out = os.path.join(ctx.out_dir, f"phase7_overview{tag}.png")
    overview(ctx, lab, out)
    print("saved", out)
    fence_debug_picture(ctx, lab, os.path.join(ctx.out_dir, f"fence_debug{tag}.png"))
    class1_gallery(ctx, lab, cands, os.path.join(ctx.out_dir, f"class1_gallery_p7{tag}.png"))
    print("PHASE 7 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
