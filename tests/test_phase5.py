"""Phase 5 check: per-point building edges, on a real file.

    python -m tests.test_phase5 input.las
Runs phases 1-4, then Phase 5, and writes to OUT_ROOT/<stem>/:
  phase5_overview.png  - colour image | building points by reason (roof, rooftop structure, removed branch,
                         wall, under roof, drone skin)
  phase5_profiles.png  - side cross-sections of the largest buildings, every point coloured by its label
"""

import os
import sys

import matplotlib

if matplotlib.get_backend().lower().startswith("module://"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from sptin_v4 import config as C  # noqa: E402

COLS = {1: (1, 0, 0), 2: (1, 0.6, 0), 3: (0, 0.9, 0), 4: (0, 0.4, 1), 5: (0.6, 0, 1), 6: (1, 0, 1)}
NAMES = ["roof", "rooftop structure", "removed: branch", "wall", "under roof", "drone skin"]


def overview(ctx, out):
    idx, code = ctx.p5_debug
    R = ctx.rasters
    H, W = ctx.grid.shape
    if "rgb" in R:
        base = np.flipud(R["rgb"]).astype(float)
        base /= max(base.max(), 1e-9)
    else:
        base = np.repeat(np.flipud(R["hillshade"])[..., None], 3, axis=2).astype(float)
        base /= max(base.max(), 1e-9)
    img = base * 0.55
    cy, cx = np.divmod(ctx.cell[idx], W)
    for k, col in COLS.items():
        m = code == k
        img[H - 1 - cy[m], cx[m]] = col
    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    ax[0].imshow(np.clip(base, 0, 1))
    ax[1].imshow(np.clip(img, 0, 1))
    for a in ax:
        a.axis("off")
    ax[1].legend(handles=[Patch(color=v, label=n) for v, n in zip(COLS.values(), NAMES)], loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def profiles(ctx, out, n=4):
    idx, code = ctx.p5_debug
    full = np.zeros(ctx.n, np.uint8)
    full[idx] = code
    B = ctx.rasters["bldg_accepted"]
    bidp = B.ravel()[ctx.cell]
    ids, cnt = np.unique(bidp[bidp > 0], return_counts=True)
    big = ids[np.argsort(cnt)[::-1][:n]]
    fig, axs = plt.subplots(len(big), 1, figsize=(15, 3.6 * len(big)))
    axs = np.atleast_1d(axs)
    for ax, b in zip(axs, big):
        xy = ctx.xyz[bidp == b, :2]
        c = xy.mean(0)
        vt = np.linalg.svd(xy - c, full_matrices=False)[2]
        across = vt[1]
        along = vt[0]
        ta, wa = (ctx.xyz[:, :2] - c) @ along, (ctx.xyz[:, :2] - c) @ across
        half = np.abs((xy - c) @ across).max() + 5
        mm = (np.abs(ta) < 0.4) & (np.abs(wa) < half)
        ax.scatter(wa[mm], ctx.xyz[mm, 2], s=3, c="0.8")
        for k, col in COLS.items():
            mk = mm & (full == k)
            ax.scatter(wa[mk], ctx.xyz[mk, 2], s=6, color=col)
        ax.set_title(f"building {b}: cross-section through the middle (grey = not building)")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main(path):
    from sptin_v4.building.edge_refine import refine_building_points
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters
    from tests.test_phase4 import run_from_ctx

    C.PHASE5["debug"] = True
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    build_map_rasters(ctx)
    tag = ""
    if os.environ.get("NO_DALES"):
        tag = "_nodales"
        print("NO_DALES set: DALES voter switched off for this run (outputs end in _nodales)")
    else:
        run_dales(ctx)
    run_flair(ctx)
    run_from_ctx(ctx)
    R = ctx.rasters
    np.savez(os.path.join(ctx.out_dir, f"diag{tag}.npz"), cell=ctx.cell.astype(np.int32),
             ndsm=R["ndsm"].astype(np.float32), rough=R["rough"].astype(np.float32),
             jump=R["jump"].astype(np.float32), cand_label=R["cand_label"].astype(np.int32),
             rough_max=np.float32(C.CAND_SMOOTH_MAX_ROUGH[ctx.modality]),
             min_hag=np.float32(C.CAND_MIN_HAG), jump_max=np.float32(C.CAND_SPLIT_JUMP_M))
    ctx.labels = np.zeros(ctx.n, np.uint8)
    refine_building_points(ctx)
    grid4 = (ctx.rasters["bldg_accepted"].ravel()[ctx.cell] > 0) & ~ctx.is_ground & (ctx.hag >= 0.3)
    b5 = ctx.labels == C.CLS_BUILDING
    print(f"phase 4 grid points {int(grid4.sum()):,} -> phase 5 building points {int(b5.sum()):,} "
          f"({np.mean(b5[grid4]):.1%} of grid points kept, {int((b5 & ~grid4).sum()):,} added outside the grid)")
    print("phase 5:", ctx.reports["phase5"])
    np.save(os.path.join(ctx.out_dir, f"building_mask{tag}.npy"), np.packbits(b5))
    print(f"saved building_mask{tag}.npy (packed bits, one per point, file order) for tools.score_vs_reference")
    overview(ctx, os.path.join(ctx.out_dir, f"phase5_overview{tag}.png"))
    profiles(ctx, os.path.join(ctx.out_dir, f"phase5_profiles{tag}.png"))
    print("saved", os.path.join(ctx.out_dir, f"phase5_overview{tag}.png"), f"and phase5_profiles{tag}.png")
    print("PHASE 5 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
