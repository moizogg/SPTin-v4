"""Score our classified file against a reference classification, for every class (scoring only, never tuning).

    python -m tools.score_classes OURS.laz REFERENCE.las

The reference can be the original input when the provider already classified it (e.g. IGN LiDAR HD,
AHN, USGS 3DEP). Points are matched one to one when both files hold the same points in the same order,
otherwise by nearest neighbour (<= 0.05 m). Classes are compared in groups both sides agree on:
    ground (2, 9 water), vegetation (3, 4, 5), building (6), other (everything else in the reference:
    bridges, wires, noise, ... these points are left out of the scores and only counted).
Prints per group: precision (of what we call X, how much the reference calls X), recall (of what the
reference calls X, how much we found), IoU, and the confusion table; vegetation height classes 3/4/5 are
also scored on their own when the reference has them. Writes score_classes.json next to OURS.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

GROUPS = {"ground": (2, 9), "vegetation": (3, 4, 5), "building": (6,), "unclassified": (1,), "fence": (20,)}


def _group(cls: np.ndarray, ours: bool) -> np.ndarray:
    out = np.full(cls.shape, "other", dtype=object)
    for g, codes in GROUPS.items():
        if g == "fence" and not ours:
            continue
        out[np.isin(cls, codes)] = g
    return out


def _read(path):
    import laspy
    las = laspy.read(path)
    return np.vstack([las.x, las.y, las.z]).T, np.asarray(las.classification).astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("ref")
    ap.add_argument("--match-tol", type=float, default=0.05)
    a = ap.parse_args()
    xo, co = _read(a.ours)
    xr, cr = _read(a.ref)
    if len(xo) == len(xr) and np.allclose(xo[:: max(1, len(xo) // 10000)], xr[:: max(1, len(xr) // 10000)], atol=1e-3):
        ref = cr
        matched = np.ones(len(xo), bool)
        how = "same points, same order"
    else:
        from scipy.spatial import cKDTree
        d, j = cKDTree(xr).query(xo, distance_upper_bound=a.match_tol)
        matched = np.isfinite(d)
        ref = np.zeros(len(xo), np.int64)
        ref[matched] = cr[j[matched]]
        how = f"nearest neighbour <= {a.match_tol} m ({matched.mean():.1%} matched)"
    u, n = np.unique(cr, return_counts=True)
    print(f"Matching: {how}")
    print("Reference classes: " + "  ".join(f"{int(c)}:{k / len(cr):.1%}" for c, k in zip(u, n)))
    if len(u) <= 2 and set(u.tolist()) <= {0, 1, 2}:
        print("The reference is basically unclassified: nothing to score against.")
        return
    go, gr = _group(co[matched], True), _group(ref[matched], False)
    keep = gr != "other"
    print(f"Scored points: {keep.sum():,} ({(~keep).sum():,} reference points in other classes left out)\n")
    go, gr = go[keep], gr[keep]
    res = {}
    print(f"{'class':14s}{'precision':>10s}{'recall':>9s}{'IoU':>8s}   (ours / reference / both)")
    for g in ("ground", "vegetation", "building", "unclassified"):
        o, r = go == g, gr == g
        tp = int((o & r).sum())
        p = tp / max(int(o.sum()), 1)
        rc = tp / max(int(r.sum()), 1)
        iou = tp / max(int((o | r).sum()), 1)
        res[g] = {"precision": round(p, 4), "recall": round(rc, 4), "iou": round(iou, 4),
                  "ours": int(o.sum()), "ref": int(r.sum())}
        print(f"{g:14s}{p:10.1%}{rc:9.1%}{iou:8.1%}   ({int(o.sum()):,} / {int(r.sum()):,} / {tp:,})")
    acc = float(np.mean(go == gr))
    print(f"\nOverall agreement (ground / vegetation / building / unclassified): {acc:.1%}")
    import pandas as pd
    tab = pd.crosstab(pd.Series(gr, name="reference"), pd.Series(go, name="ours"))
    print("\nWhere the points went (rows = reference, columns = ours):")
    print(tab.to_string())
    if np.isin(ref[matched][keep], (3, 4, 5)).any():
        vr = np.isin(ref[matched][keep], (3, 4, 5)) & np.isin(co[matched][keep], (3, 4, 5))
        same = float(np.mean(ref[matched][keep][vr] == co[matched][keep][vr])) if vr.any() else float("nan")
        print(f"\nVegetation height class (3/4/5) agreement where both say vegetation: {same:.1%}")
        res["veg_height_agreement"] = round(same, 4)
    if (co[matched][keep] == 20).any():
        f = co[matched][keep] == 20
        u2, n2 = np.unique(ref[matched][keep][f], return_counts=True)
        print("Our fence points (20) in the reference: " + "  ".join(f"{int(c)}:{k / f.sum():.0%}" for c, k in zip(u2, n2)))
    res["overall"] = round(acc, 4)
    with open(os.path.splitext(a.ours)[0] + "_score_classes.json", "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
