"""Phase 6 check: vegetation 3/4/5 vs unclassified (cars, trucks, containers, clutter) on a real file.

    python -m tests.test_phase6 input.las            (NO_DALES=1 to switch the DALES voter off)
Runs phases 1-5, then Phase 6 (car shapes, plant votes, 3/4/5 height split), and writes to OUT_ROOT/<stem>/:
  phase6_overview.png  - colour image | top-view classes | side view of a strip through the middle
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

CLS_COL = {0: (0.3, 0.3, 0.3), 1: (1.0, 0.0, 1.0), 2: (0.55, 0.4, 0.25), 3: (0.6, 0.95, 0.4),
           4: (0.2, 0.75, 0.2), 5: (0.0, 0.45, 0.1), 6: (1.0, 0.1, 0.1), 20: (1.0, 0.85, 0.0)}
CLS_NAME = {1: "1 unclassified (cars, clutter)", 2: "2 ground", 3: "3 low veg <0.5 m", 4: "4 medium veg 0.5-2 m",
            5: "5 high veg >=2 m", 6: "6 building", 20: "20 fence"}


def class_image(ctx, lab):
    """Top-view: class of the highest point per cell (ground shows where nothing stands)."""
    H, W = ctx.grid.shape
    order = np.argsort(ctx.xyz[:, 2])                      # later writes win -> highest point per cell
    top = np.zeros(H * W, np.int32)
    top[ctx.cell[order]] = lab[order]
    img = np.zeros((H * W, 3))
    for c, col in CLS_COL.items():
        img[top == c] = col
    img[~np.isin(np.arange(H * W), ctx.cell)] = 0
    return np.flipud(img.reshape(H, W, 3))


def side_view(ctx, lab, ax, width_m=3.0):
    y = ctx.xyz[:, 1]
    mid = np.median(y)
    m = np.abs(y - mid) < width_m / 2
    if m.sum() > 400_000:
        m &= np.random.default_rng(0).random(ctx.n) < 400_000 / m.sum()
    cols = np.array([CLS_COL.get(int(c), (0.3, 0.3, 0.3)) for c in lab[m]])
    ax.scatter(ctx.xyz[m, 0] - ctx.xyz[m, 0].min(), ctx.xyz[m, 2], s=0.5, c=cols)
    ax.set_title(f"side view: {width_m:.0f} m strip through the middle (west -> east)")
    ax.set_aspect("equal")


def overview(ctx, lab, out):
    R = ctx.rasters
    base = np.flipud(R["rgb"]).astype(float) / 255.0 if "rgb" in R else np.flipud(R["hillshade"])
    fig = plt.figure(figsize=(20, 14))
    a1 = fig.add_subplot(2, 2, 1)
    a1.imshow(base, cmap=None if base.ndim == 3 else "gray")
    a2 = fig.add_subplot(2, 2, 2)
    a2.imshow(class_image(ctx, lab))
    a2.legend(handles=[Patch(color=CLS_COL[c], label=n) for c, n in CLS_NAME.items()], loc="lower right", fontsize=9)
    for a in (a1, a2):
        a.axis("off")
    a3 = fig.add_subplot(2, 1, 2)
    side_view(ctx, lab, a3)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def class1_gallery(ctx, lab, cands, out, max_items=24, min_area_m2=4.0, min_hag=1.0):
    """Numbered close-ups of every sizeable class 1 object, with what the building stage said about it."""
    from scipy import ndimage
    H, W = ctx.grid.shape
    res = ctx.grid.res
    m = (lab == C.CLS_UNCLASSIFIED) & (ctx.hag >= min_hag)
    occ = np.zeros(H * W, bool)
    occ[ctx.cell[m]] = True
    objs, n = ndimage.label(occ.reshape(H, W), structure=np.ones((3, 3), int))
    if n == 0:
        print("class 1 gallery: no class 1 objects")
        return
    area = np.bincount(objs.ravel(), minlength=n + 1)[1:] * res * res
    keep = [k + 1 for k in np.argsort(area)[::-1] if area[k] >= min_area_m2][:max_items]
    hmax = np.zeros(n + 1)
    np.maximum.at(hmax, objs.ravel()[ctx.cell[m]], ctx.hag[m])
    cl = ctx.rasters.get("cand_label")
    w_cols = [c for c in cands.columns if c.startswith("w_")] if cands is not None else []
    rgb = ctx.rasters["rgb"] if "rgb" in ctx.rasters else None
    cimg = np.flipud(class_image(ctx, lab))
    cols = 4
    rows = int(np.ceil(len(keep) / cols))
    fig, axs = plt.subplots(rows * 2, cols, figsize=(cols * 4.2, rows * 8.6))
    axs = np.atleast_2d(axs)
    lines = []
    for i, k in enumerate(keep):
        yy, xx = np.nonzero(objs == k)
        pad = max(10, int(4.0 / res))
        y0, y1 = max(yy.min() - pad, 0), min(yy.max() + pad, H)
        x0, x1 = max(xx.min() - pad, 0), min(xx.max() + pad, W)
        sl = (slice(y0, y1), slice(x0, x1))
        txt = "not a building candidate"
        if cl is not None and cands is not None:
            ids = cl[objs == k]
            ids = ids[ids > 0]
            if len(ids):
                cid = int(np.bincount(ids).argmax())
                if cid in cands.index:
                    c = cands.loc[cid]
                    neg = sorted(((c[w], w[2:]) for w in w_cols if c[w] <= -0.5))[:3]
                    txt = (f"cand {cid}: score {c['total']:+.1f} {c.get('status', '')}"
                           + ("\nsunk by " + ", ".join(f"{nm} {v:+.1f}" for v, nm in neg) if neg else ""))
        vc = ctx.reports.get("veg_contrib")
        pm = m & (objs.ravel()[ctx.cell] == k)
        if vc and pm.any():
            tot = np.nanmedian(np.nan_to_num(ctx.feats["veg_total"][pm], nan=0.0))
            med = {nm: float(np.median(np.asarray(v[pm], np.float32))) for nm, v in vc.items()}
            negs = sorted((v, nm) for nm, v in med.items() if v <= -0.3)[:2]
            pos = sorted(((v, nm) for nm, v in med.items() if v >= 0.3), reverse=True)[:2]
            txt += (f"\nplant score {tot:+.1f}"
                    + (" | for: " + ", ".join(f"{nm} {v:+.1f}" for v, nm in pos) if pos else "")
                    + (" | against: " + ", ".join(f"{nm} {v:+.1f}" for v, nm in negs) if negs else ""))
        title = f"#{i + 1}  {area[k - 1]:.0f} m2, up to {hmax[k]:.1f} m\n{txt}"
        lines.append(f"#{i + 1}: {area[k - 1]:.0f} m2, height up to {hmax[k]:.1f} m | " + txt.replace("\n", " | "))
        r, c_ = divmod(i, cols)
        a0, a1 = axs[2 * r, c_], axs[2 * r + 1, c_]
        if rgb is not None:
            a0.imshow(rgb[sl], origin="lower")
        a0.contour((objs[sl] == k), [0.5], colors="cyan", linewidths=1.2)
        a0.set_title(title, fontsize=8)
        a1.imshow(cimg[sl], origin="lower")
        a1.contour((objs[sl] == k), [0.5], colors="cyan", linewidths=1.2)
    for a in axs.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=70)
    plt.close(fig)
    print("class 1 gallery (largest first):")
    print("\n".join(lines))
    print("saved", out)


def run_phase6(ctx):
    """Phase 6 on a context that has finished Phase 5. Returns the class array (fences not run yet)."""
    from sptin_v4.vegetation.veg_engine import compute_veg_scores, detect_cars, finalize_vegetation
    detect_cars(ctx)
    compute_veg_scores(ctx)
    finalize_vegetation(ctx)
    lab = ctx.labels.copy()
    lab[ctx.is_ground] = C.CLS_GROUND
    left = int((lab == 0).sum())
    assert left == 0, f"{left} points still undecided"
    share = {c: float(np.mean(lab == c)) for c in (1, 2, 3, 4, 5, 6)}
    print("phase 6: voters", ctx.reports.get("veg_voters"), "| car-shaped objects", ctx.reports.get("n_car_like"),
          "| pylon/mast body points", ctx.reports.get("pole_column_points", 0))
    print("vegetation objects:", ctx.reports.get("veg_objects"))
    print("green reference:", ctx.reports.get("veg_green_ref"), "| paint/plastic points:", ctx.reports.get("paint_points"),
          "| plant head start:", C.VEG_PRIOR)
    print("class shares: " + "  ".join(f"{c}:{v:.1%}" for c, v in share.items()))
    if "dales_struct" in ctx.probs:
        ps = np.nan_to_num(ctx.probs["dales_struct"], nan=0.0)
        m = (ps > 0.5) & (ctx.hag > 1.0)
        if m.any():
            print(f"SPT pole/wire points above 1 m: {int(m.sum()):,} -> vegetation {np.isin(lab[m], (3, 4, 5)).mean():.1%}, "
                  f"class 1 {np.mean(lab[m] == 1):.1%}")
    return lab


def main(path):
    C.VEG_KEEP_CONTRIB = True
    if os.environ.get("VEG_PRIOR"):
        C.VEG_PRIOR = float(os.environ["VEG_PRIOR"])
    from sptin_v4.building.edge_refine import refine_building_points
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters
    from tests.test_phase4 import run_from_ctx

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
    lab = run_phase6(ctx)
    np.save(os.path.join(ctx.out_dir, f"classes_p6{tag}.npy"), lab)
    if os.environ.get("VEG_PRIOR"):
        tag += f"_prior{C.VEG_PRIOR:g}"
    out = os.path.join(ctx.out_dir, f"phase6_overview{tag}.png")
    overview(ctx, lab, out)
    print("saved", out)
    class1_gallery(ctx, lab, cands, os.path.join(ctx.out_dir, f"class1_gallery{tag}.png"))
    print("PHASE 6 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
