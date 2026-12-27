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
    if ctx.reports.get("fence_debug_legend"):
        names = dict(ctx.reports["fence_debug_legend"])
        cols = {1: (1, 1, 0), 2: (1, 0, 0), 3: (1, 0.55, 0), 4: (0.2, 0.5, 1), 5: (0, 0.9, 0), 6: (0, 1, 1)}
    base = ctx.rasters["rgb"].astype(float) / 255 if "rgb" in ctx.rasters else np.dstack([ctx.rasters["hillshade"]] * 3)
    img = base * 0.55
    for k in cols:
        m = ndimage.binary_dilation(dbg == k)
        img[m] = cols[k]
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


def changes_since_last_run(ctx, lab, prev_path, out):
    """Compare with the previous run's classes: counts per transition and a top-view map of changes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if not os.path.exists(prev_path):
        print("changes since last run: no previous run saved")
        return
    old = np.load(prev_path)
    if old.shape != lab.shape:
        print("changes since last run: previous run has a different point count")
        return
    grp = lambda a: np.select([a == 2, np.isin(a, (3, 4, 5)), a == 6, a == 20, a == 1], [2, 4, 6, 20, 1], 0)
    go, gn = grp(old), grp(lab)
    name = {1: "class1", 2: "ground", 4: "plant", 6: "building", 20: "fence"}
    ch = go != gn
    if not ch.any():
        print("changes since last run: none")
        return
    pairs, cnt = np.unique(np.stack([go[ch], gn[ch]]), axis=1, return_counts=True)
    order = np.argsort(cnt)[::-1]
    print("changes since last run (points):", ", ".join(
        f"{name.get(int(pairs[0, i]), pairs[0, i])}->{name.get(int(pairs[1, i]), pairs[1, i])} {cnt[i]:,}" for i in order[:8]))
    cols = {(4, 1): (1, 0, 1), (1, 4): (0, 0.8, 0), (4, 20): (1, 1, 0), (1, 20): (1, 0.6, 0), (20, 1): (0, 1, 1), (20, 4): (0, 0.4, 1)}
    names = {(4, 1): "plant -> class 1", (1, 4): "class 1 -> plant", (4, 20): "plant -> fence",
             (1, 20): "class 1 -> fence", (20, 1): "fence -> class 1", (20, 4): "fence -> plant"}
    H, W = ctx.grid.shape
    base = ctx.rasters["rgb"].astype(float) / 255 * 0.45 if "rgb" in ctx.rasters else np.zeros((H, W, 3))
    img = base.copy().reshape(-1, 3)
    for (a, b), c in cols.items():
        m = ch & (go == a) & (gn == b)
        if m.any():
            img[np.unique(ctx.cell[m])] = c
    fig, ax = plt.subplots(figsize=(14, 14 * H / W))
    ax.imshow(img.reshape(H, W, 3), origin="lower")
    ax.legend(handles=[Patch(color=c, label=names[k]) for k, c in cols.items()], loc="lower right", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)
    print("saved", out)


def run_phase7(ctx):
    """Vegetation votes, fences, then the final vegetation decision. Returns the class array."""
    from sptin_v4.fence.fence_v4 import run_fences
    from sptin_v4.vegetation.veg_engine import compute_veg_scores, detect_cars, finalize_vegetation
    detect_cars(ctx)
    compute_veg_scores(ctx)
    from sptin_v4.wires.wire_engine import detect_poles, detect_towers, detect_wires
    detect_wires(ctx)
    detect_towers(ctx)
    detect_poles(ctx)
    print("wires:", ctx.reports.get("wires"), "| towers:", ctx.reports.get("towers"), "| poles:", ctx.reports.get("poles"))
    seg = run_fences(ctx)
    finalize_vegetation(ctx)
    from sptin_v4.cleanup import tidy_unclassified
    tidy_unclassified(ctx)
    lab = ctx.labels.copy()
    lab[ctx.is_ground] = C.CLS_GROUND
    assert int((lab == 0).sum()) == 0, "points still undecided"
    print("phase 7: fence segments", ctx.reports.get("fence_decisions"), "| fence points", ctx.reports.get("n_fence_points"))
    print("wall-seed rules, share of raised cells passing:", ctx.reports.get("fence_seed_pass"))
    print("fence calibration:", ctx.reports.get("fence_calibration"), "| SPT agreement:", ctx.reports.get("spt_agreement"),
          "| continuity joins:", ctx.reports.get("fence_continuity_joins"))
    print("tidy class 1:", ctx.reports.get("tidy_unclassified"))
    share = {c: float(np.mean(lab == c)) for c in (1, 2, 3, 4, 5, 6, 14, 15, 17, 20, 64)}
    print("class shares: " + "  ".join(f"{c}:{v:.1%}" for c, v in share.items()))
    if len(seg):
        with __import__("pandas").option_context("display.width", 200):
            show = seg.sort_values("length_m", ascending=False).head(15)
            cols = [c for c in ["length_m", "height_m", "sigma_u", "flat", "straight", "cover", "plant", "thick_m",
                                "roof_frac", "green_mean", "total", "group_score", "decision"] if c in show.columns]
            print(show[cols].round(2).to_string())
    return lab


def main(path):
    from tests.p5_cache import apply_overrides, context_after_phase5
    apply_overrides()
    C.VEG_KEEP_CONTRIB = True
    tag = "_nodales" if os.environ.get("NO_DALES") else ""
    ctx, cands = context_after_phase5(path, tag)
    lab = run_phase7(ctx)
    prev = os.path.join(ctx.out_dir, f"classes_p7{tag}.npy")
    changes_since_last_run(ctx, lab, prev, os.path.join(ctx.out_dir, f"changes{tag}.png"))
    np.save(prev, lab)
    out = os.path.join(ctx.out_dir, f"phase7_overview{tag}.png")
    overview(ctx, lab, out)
    print("saved", out)
    fence_debug_picture(ctx, lab, os.path.join(ctx.out_dir, f"fence_debug{tag}.png"))
    class1_gallery(ctx, lab, cands, os.path.join(ctx.out_dir, f"class1_gallery_p7{tag}.png"),
                   min_hag=float(os.environ.get("GALLERY_MIN_HAG", "1.0")))
    print("PHASE 7 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
