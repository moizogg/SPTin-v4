"""Score our building points against a reference classification of the same area.

    python -m tools.score_vs_reference ours.las reference.las [--ref-building 6]

`ours.las` is the input we classified (only its coordinates are read); our result is
OUT_ROOT/<stem>/building_mask.npy written by tests.test_phase5. The reference is
any already-classified LAS/LAZ of the same area (vendor delivery, another tool). It is
only used to score, never to train or tune on.

Points are matched one to one if both files hold the same points in the same order;
otherwise each of our points takes the class of the nearest reference point within
--match-tol metres (unmatched points are left out and counted).

Writes to OUT_ROOT/<stem>/:
  score_overview.png  top view: green = both say building, red = only we say building,
                      blue = only the reference says building; numbered boxes = misses / false objects
  score.json          the numbers below
"""

import argparse
import json
import os

import numpy as np

OUT_ROOT = "/content/sptin_out"


def read_xyz_class(path):
    import laspy
    las = laspy.read(path)
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    return xyz, np.asarray(las.classification).astype(np.int32)


def match_reference(xyz, ref_xyz, ref_cls, tol):
    """Reference class for each of our points (-1 where nothing is within tol)."""
    if len(xyz) == len(ref_xyz) and np.abs(xyz - ref_xyz).max() <= tol:
        return ref_cls.copy(), "same points, same order"
    from scipy.spatial import cKDTree
    d, j = cKDTree(ref_xyz).query(xyz, k=1, distance_upper_bound=tol, workers=-1)
    out = np.full(len(xyz), -1, np.int32)
    ok = np.isfinite(d)
    out[ok] = ref_cls[j[ok]]
    return out, f"nearest reference point within {tol} m"


def _components(mask2d):
    from scipy import ndimage
    lab, n = ndimage.label(mask2d, structure=np.ones((3, 3)))
    return lab, n


def score(xyz, ours, ref_cls, ref_building, cell=0.5, min_obj_m2=2.0):
    """Point and object scores. ours: bool per point; ref_cls: int per point (-1 = unmatched)."""
    ok = ref_cls >= 0
    truth = np.isin(ref_cls, list(ref_building))
    o, t = ours[ok], truth[ok]
    tp, fp, fn = int((o & t).sum()), int((o & ~t).sum()), int((~o & t).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    res = {
        "points_scored": int(ok.sum()), "points_unmatched": int((~ok).sum()),
        "true_positive": tp, "false_positive": fp, "missed": fn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
        "iou": round(tp / max(tp + fp + fn, 1), 4),
    }
    # what the reference calls our false building points
    cls, cnt = np.unique(ref_cls[ok & ours & ~truth], return_counts=True)
    res["our_false_points_by_reference_class"] = {int(c): int(n) for c, n in zip(cls, cnt)}
    cls, cnt = np.unique(ref_cls[ok], return_counts=True)
    res["reference_class_counts"] = {int(c): int(n) for c, n in zip(cls, cnt)}

    # objects on a top-view grid
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    ci = ((xyz[:, 0] - x0) / cell).astype(np.int64)
    cj = ((xyz[:, 1] - y0) / cell).astype(np.int64)
    W, H = ci.max() + 1, cj.max() + 1
    flat = cj * W + ci

    def cells(m):
        g = np.zeros(H * W, bool)
        g[flat[m]] = True
        return g.reshape(H, W)

    g_t, g_o, g_any = cells(ok & truth), cells(ours), cells(np.ones(len(xyz), bool))
    a = cell * cell
    objs = {"reference_buildings": [], "our_false_objects": []}
    lab, n = _components(g_t)
    pt_obj = np.where(ok & truth, lab[cj, ci], 0)
    for k in range(1, n + 1):
        m = lab == k
        area = m.sum() * a
        if area < min_obj_m2:
            continue
        cov = (m & g_o).sum() / m.sum()
        yy, xx = np.nonzero(m)
        objs["reference_buildings"].append({
            "area_m2": round(float(area), 1), "found_share": round(float(cov), 3),
            "x": round(float(x0 + (xx.mean() + 0.5) * cell), 1), "y": round(float(y0 + (yy.mean() + 0.5) * cell), 1),
            "box": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())], "obj": k})
    lab, n = _components(g_o & ~g_t)
    for k in range(1, n + 1):
        m = lab == k
        area = m.sum() * a
        if area < min_obj_m2:
            continue
        yy, xx = np.nonzero(m)
        objs["our_false_objects"].append({
            "area_m2": round(float(area), 1),
            "x": round(float(x0 + (xx.mean() + 0.5) * cell), 1), "y": round(float(y0 + (yy.mean() + 0.5) * cell), 1),
            "box": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]})
    rb = objs["reference_buildings"]
    res["reference_building_objects"] = len(rb)
    res["objects_found_50pct"] = int(sum(b["found_share"] >= 0.5 for b in rb))
    res["objects_missed"] = int(sum(b["found_share"] < 0.5 for b in rb))
    res["our_false_objects"] = len(objs["our_false_objects"])
    grids = {"truth": g_t, "ours": g_o, "any": g_any, "pt_obj": pt_obj}
    return res, objs, grids


def picture(grids, objs, out):
    import matplotlib
    if matplotlib.get_backend().lower().startswith("module://"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    t, o, anyp = grids["truth"], grids["ours"], grids["any"]
    img = np.zeros(t.shape + (3,))
    img[anyp] = 0.35
    img[t & o] = (0.1, 0.85, 0.1)
    img[o & ~t] = (1, 0.15, 0.15)
    img[t & ~o] = (0.2, 0.5, 1)
    H, W = t.shape
    fig, ax = plt.subplots(figsize=(14, 14 * H / max(W, 1) + 0.5))
    ax.imshow(img, origin="lower", interpolation="nearest")
    k = 0
    for b in objs["reference_buildings"]:
        if b["found_share"] < 0.5:
            k += 1
            x0, y0, x1, y1 = b["box"]
            ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, fill=False, ec="cyan", lw=1.5))
            ax.text(x1 + 4, y1 + 4, f"M{k}", color="cyan", fontsize=10, weight="bold")
            b["tag"] = f"M{k}"
    k = 0
    for b in objs["our_false_objects"]:
        k += 1
        x0, y0, x1, y1 = b["box"]
        ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, fill=False, ec="yellow", lw=1.5))
        ax.text(x1 + 4, y1 + 4, f"F{k}", color="yellow", fontsize=10, weight="bold")
        b["tag"] = f"F{k}"
    ax.legend(handles=[Patch(color=(0.1, 0.85, 0.1), label="both: building"),
                       Patch(color=(1, 0.15, 0.15), label="only ours: building"),
                       Patch(color=(0.2, 0.5, 1), label="only reference: building"),
                       Patch(ec="cyan", fc="none", label="M = reference building we missed (<50% found)"),
                       Patch(ec="yellow", fc="none", label="F = our false building object")],
              loc="upper right", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


DALES_NAMES = ["ground", "veg", "car", "truck", "wire", "fence", "pole", "building"]


def explain_missed(objs, pt_obj, xyz, hag, dales, cands, cand_min_hag=1.0, cand_min_area=6.0, diag=None):
    """One line per missed reference building: why our pipeline did not call it building."""
    lines = []
    for b in objs["reference_buildings"]:
        if "tag" not in b:
            continue
        m = pt_obj == b["obj"]
        parts = [f"{b['tag']} ({b['area_m2']} m2, {int(m.sum())} pts)"]
        why = []
        if hag is not None:
            h = hag[m]
            low = float(np.mean(h < cand_min_hag))
            parts.append(f"height above ground median {np.median(h):.2f} m, {low:.0%} below {cand_min_hag} m")
            if low > 0.5:
                why.append("too low: our ground filter took it, or it is under 1 m tall")
        if dales is not None:
            arg = np.argmax(dales[m], axis=1)
            sh = np.bincount(arg, minlength=8) / max(len(arg), 1)
            top = np.argsort(sh)[::-1][:3]
            parts.append("SPT says " + ", ".join(f"{DALES_NAMES[i]} {sh[i]:.0%}" for i in top if sh[i] > 0.02))
        if cands is not None and len(cands):
            d = np.hypot(cands["cx"] - b["x"], cands["cy"] - b["y"])
            j = int(np.argmin(d.values))
            c = cands.iloc[j]
            near = d.iloc[j] <= max(3.0, np.sqrt(b["area_m2"]))
            if near:
                st = c.get("status", "")
                parts.append(f"candidate {cands.index[j]} ({c['area_m2']:.1f} m2, score {c['total']:+.2f}, {st})")
                w = {k[2:]: c[k] for k in cands.columns if k.startswith("w_") and c[k] <= -0.75}
                if w:
                    why.append("voted down by " + ", ".join(f"{k} {v:+.1f}" for k, v in sorted(w.items(), key=lambda t: t[1])))
            else:
                parts.append(f"no candidate here (nearest {d.iloc[j]:.0f} m away)")
                if diag is not None:
                    cl = diag["cell"][m]
                    nd = diag["ndsm"].ravel()[cl]
                    ro = diag["rough"].ravel()[cl]
                    ju = diag["jump"].ravel()[cl]
                    el = nd >= float(diag["min_hag"])
                    sm = np.nan_to_num(ro, nan=np.inf) <= float(diag["rough_max"])
                    jo = ju < float(diag["jump_max"])
                    parts.append(f"raster: raised {el.mean():.0%}, smooth {sm.mean():.0%} (rough median {np.nanmedian(ro):.3f}, "
                                 f"limit {float(diag['rough_max']):.2f}), no-jump {jo.mean():.0%}, seed {(el & sm & jo).mean():.0%}")
                    if (el & sm & jo).mean() < 0.3:
                        why.append("not smooth enough to start a candidate (rough surface)" if sm.mean() < 0.5
                                   else "height jumps inside it stop a candidate from starting")
                if b["area_m2"] < cand_min_area and not why:
                    why.append(f"smaller than the {cand_min_area} m2 candidate minimum")
                elif not why:
                    why.append("never became a candidate (merged into something else or cut off)")
        lines.append("  " + " | ".join(parts) + ("\n      -> " + "; ".join(why) if why else ""))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("ref")
    ap.add_argument("--mask", default=None)
    ap.add_argument("--ref-building", default="6", help="reference class codes that mean building, comma separated")
    ap.add_argument("--match-tol", type=float, default=0.05)
    ap.add_argument("--cell", type=float, default=0.5)
    ap.add_argument("--experts-dir", default="/content/drive/MyDrive/sptin_cache/experts")
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.las))[0]
    out_dir = os.path.join(OUT_ROOT, stem)
    mask_path = a.mask or os.path.join(out_dir, "building_mask.npy")
    tag = os.path.splitext(os.path.basename(mask_path))[0].replace("building_mask", "")

    xyz, _ = read_xyz_class(a.las)
    ours = np.unpackbits(np.load(mask_path))[: len(xyz)].astype(bool)
    ref_xyz, ref_cls = read_xyz_class(a.ref)
    print(f"ours {len(xyz):,} points ({ours.sum():,} building) | reference {len(ref_xyz):,} points")
    cls, cnt = np.unique(ref_cls, return_counts=True)
    print("reference classes:", {int(c): int(n) for c, n in zip(cls, cnt)})
    ref_on_ours, how = match_reference(xyz, ref_xyz, ref_cls, a.match_tol)
    print("matching:", how)
    ref_b = {int(s) for s in a.ref_building.split(",")}
    res, objs, grids = score(xyz, ours, ref_on_ours, ref_b, cell=a.cell)
    picture(grids, objs, os.path.join(out_dir, f"score_overview{tag}.png"))

    print(f"\nPOINTS  precision {res['precision']:.1%} (of our building points, share that is building)")
    print(f"        recall    {res['recall']:.1%} (of true building points, share we found)")
    print(f"        F1 {res['f1']:.1%}   IoU {res['iou']:.1%}   unmatched {res['points_unmatched']:,}")
    print(f"        our false building points by reference class: {res['our_false_points_by_reference_class']}")
    print(f"OBJECTS reference buildings {res['reference_building_objects']}: found {res['objects_found_50pct']}, "
          f"missed {res['objects_missed']} | our false objects {res['our_false_objects']}")
    for b in objs["reference_buildings"]:
        if "tag" in b:
            print(f"  {b['tag']}: missed building {b['area_m2']} m2 ({b['found_share']:.0%} found) at x={b['x']} y={b['y']}")
    for b in objs["our_false_objects"]:
        print(f"  {b['tag']}: false building {b['area_m2']} m2 at x={b['x']} y={b['y']}")
    hag = dales = cands = None
    hp = os.path.join(a.experts_dir, f"{stem}_hag_f32.npy")
    dp = os.path.join(a.experts_dir, f"{stem}_dales_probs_f16.npy")
    cp = os.path.join(out_dir, "building_candidates.csv")
    if os.path.exists(hp):
        hag = np.load(hp, mmap_mode="r")
    if os.path.exists(dp) and tag != "_nodales":
        dales = np.load(dp, mmap_mode="r")
    if os.path.exists(cp):
        import pandas as pd
        cands = pd.read_csv(cp, index_col=0)
    diag = None
    dg = os.path.join(out_dir, f"diag{tag}.npz")
    if os.path.exists(dg):
        diag = dict(np.load(dg))
    if res["objects_missed"]:
        print("\nWHY MISSED")
        for ln in explain_missed(objs, grids["pt_obj"], xyz, hag, dales, cands, diag=diag):
            print(ln)
    for b in objs["reference_buildings"] + objs["our_false_objects"]:
        b.pop("box", None)
        b.pop("obj", None)
    with open(os.path.join(out_dir, f"score{tag}.json"), "w") as f:
        json.dump({"summary": res, **objs}, f, indent=1)
    print("saved", os.path.join(out_dir, f"score_overview{tag}.png"), f"and score{tag}.json")


if __name__ == "__main__":
    main()
