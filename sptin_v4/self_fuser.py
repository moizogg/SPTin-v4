"""Second opinion on building / vegetation, learned from the file itself. Last step of the classifier, drone
data with colour only (switch: SELF_FUSER in config.py). Also runs on its own on any finished result:

    python -m sptin_v4.self_fuser cloud.laz --classes classes.npy --out new_classes.npy [--spt spt_probs.npy]

No outside data and no hand labels. The teacher is the part of the file's own result where everything agrees
(class, colour, SPT when given, all neighbours). Two LightGBM models learn from it, each blind to what the other sees:
  shape  geometry and height only
  look   colour and SPT only
so a mistake made by colour can be caught by shape and the other way round. The cloud is split into squares and every
square is judged by models that never saw it. For yellow, brown and faintly green points a third small model learns
from the shape scores which of these colours are plants in this file (COLOUR_FROM_SHAPE). A point changes class only when the evidence is clear.
Building <-> vegetation is decided point by point. Unclassified and fence points only become building, and only as
whole blocks at roof height that are wide and shaped like the file's roofs. Ground, wires, towers and poles are never touched.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sptin_v4 import config as C_

logger = logging.getLogger("sptin_v4")

VOX = 0.25          # m, one decision per voxel
MIN_H = 0.5         # m above ground
BLOCK = 12.0        # m, squares for the "never saw it" split
FOLDS = 4
MAX_TRAIN = 60000   # voxels per class and fold
VEG, BLD, OTHER = (3, 4, 5), 6, (1, 20)
BLOCK_H = 2.5       # m, unclassified / fence blocks: at least this high ...
BLOCK_WIDE = 2.0    # ... and this wide (a wall or fence is a line) ...
BLOCK_M2 = (4.0, 25.0)   # ... and this big, beside a building / alone (a truck covers about 20)
BLOCK_SURE = 0.6    # ... with this mean shape score
COLOUR_FROM_SHAPE = True   # unclear colours (yellow, brown, faint green) are learned from shape
P = dict(objective="binary", num_leaves=31, learning_rate=0.08, min_data_in_leaf=200, feature_fraction=0.7,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=0, deterministic=True)


def height_above_ground(xyz, cls, cell=1.0):
    """Lowest ground point per cell, holes filled from the nearest cells."""
    g = cls == 2
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / cell).astype(int)
    shp = tuple(ij.max(0) + 1)
    if not g.any():
        raise ValueError("no ground points (class 2) in the classes given")
    z = np.full(shp, np.inf)
    np.minimum.at(z, (ij[g, 0], ij[g, 1]), xyz[g, 2])
    hole = ~np.isfinite(z)
    k = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
    z = z[tuple(k)]
    soft = ndimage.gaussian_filter(z, 3)
    z = np.where(hole, soft, z)
    return xyz[:, 2] - ndimage.map_coordinates(z, ((xyz[:, :2] - xyz[:, :2].min(0)) / cell - 0.5).T, order=1, mode="nearest")


def voxels(xyz, use):
    q = np.floor((xyz[use] - xyz[use].min(0)) / VOX).astype(np.int64)
    d = q.max(0) + 1
    _, inv, cnt = np.unique((q[:, 0] * d[1] + q[:, 1]) * d[2] + q[:, 2], return_inverse=True, return_counts=True)
    return inv.ravel(), cnt


def shape_features(C, H, cnt):
    """Per voxel, at three sizes: how flat, how scattered, which way it faces, and the height picture around it."""
    F, names = [np.minimum(H, 25)], ["height"]
    tree = cKDTree(C)
    for k in (10, 30, 90):
        ev, nz, off = np.zeros((len(C), 3), np.float32), np.zeros(len(C), np.float32), np.zeros(len(C), np.float32)
        rad = np.zeros(len(C), np.float32)
        for a in range(0, len(C), 50000):
            d, i = tree.query(C[a:a + 50000], k=k, workers=-1)
            Q = C[i]
            m = Q.mean(1, keepdims=True)
            w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q - m, Q - m) / k)
            ev[a:a + 50000] = np.sqrt(np.maximum(w, 0))
            nz[a:a + 50000] = np.abs(v[:, 2, 0])
            off[a:a + 50000] = np.abs(np.einsum("ni,ni->n", C[a:a + 50000] - m[:, 0], v[:, :, 0]))
            rad[a:a + 50000] = d[:, -1]
        F += [ev[:, 0], ev[:, 0] / (ev[:, 2] + 1e-6), (ev[:, 1] - ev[:, 0]) / (ev[:, 2] + 1e-6), nz, off, rad]
        names += [f"{n}_{k}" for n in ("rough", "scatter", "planar", "upright", "off_plane", "reach")]
    c = 0.5
    ij = np.floor((C[:, :2] - C[:, :2].min(0)) / c).astype(int)
    shp = tuple(ij.max(0) + 1)
    top = np.full(shp, 0.0)
    np.maximum.at(top, (ij[:, 0], ij[:, 1]), H)
    here = top[ij[:, 0], ij[:, 1]]
    F += [here - H]
    names += ["under_top"]
    lap = np.abs(top - ndimage.median_filter(top, 3))
    gx, gy = np.gradient(ndimage.median_filter(top, 3), c)
    for w in (5, 11):
        for nm, r in (("bumps", ndimage.uniform_filter(lap, w)),
                      ("level", top - ndimage.uniform_filter(top, w)),
                      ("spread", ndimage.maximum_filter(top, w) - ndimage.minimum_filter(top, w)),
                      ("turn", np.sqrt(np.maximum(ndimage.uniform_filter(gx * gx + gy * gy, w)
                                                  - ndimage.uniform_filter(gx, w) ** 2 - ndimage.uniform_filter(gy, w) ** 2, 0)))):
            F.append(r[ij[:, 0], ij[:, 1]])
            names.append(f"{nm}_{w}")
    return np.column_stack(F).astype(np.float32), names, tree


def look_features(rgb, spt, tree, C):
    s = rgb.sum(1) + 1e-6
    base = [2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2], rgb[:, 0] / s, rgb[:, 1] / s, s / 3]
    names = ["excess_green", "red_share", "green_share", "bright"]
    if spt is not None:
        base += [spt[:, i] for i in range(spt.shape[1])]
        names += [f"spt{i}" for i in range(spt.shape[1])]
    B = np.column_stack(base).astype(np.float32)
    _, i = tree.query(C, k=30, workers=-1)
    M = np.empty_like(B)
    for j in range(B.shape[1]):
        M[:, j] = B[i, j].mean(1)
    sd = np.column_stack([B[i, 0].std(1), B[i, 3].std(1)])
    return np.column_stack([B, M, sd]).astype(np.float32), names + [n + "_near" for n in names] + ["green_mix", "bright_mix"], i


def squares(C):
    """Which fold each voxel belongs to: the cloud in BLOCK squares, dealt out at random."""
    b = np.floor(C[:, :2] / BLOCK).astype(np.int64)
    return np.random.default_rng(0).permutation(int((b[:, 0].max() + 1) * (b[:, 1].max() + 1)))[b[:, 0] * (b[:, 1].max() + 1) + b[:, 1]] % FOLDS


def learn(X, tb, tv, rounds, fold, rng):
    """Building score of every voxel, given by models that never saw its square; and what they used."""
    import lightgbm as lgb
    p, gain = np.zeros(len(X), np.float32), 0
    for f in range(FOLDS):
        a = [rng.permutation(np.flatnonzero(t & (fold != f)))[:MAX_TRAIN] for t in (tb, tv)]
        i = np.r_[a[0], a[1]]
        y = np.r_[np.ones(len(a[0])), np.zeros(len(a[1]))]
        w = np.where(y > 0, len(y) / 2 / len(a[0]), len(y) / 2 / len(a[1]))
        m = lgb.train(P, lgb.Dataset(X[i], y, weight=w), rounds)
        te = np.flatnonzero(fold == f)
        p[te] = m.predict(X[te])
        gain = gain + m.feature_importance("gain")
    return p, gain


def fuse(xyz, rgb, cls, spt=None, sure=0.85, log=print):
    import lightgbm as lgb
    t0 = time.time()
    rep = {}
    xyz = xyz - xyz.min(0)
    rgb = rgb.astype(np.float32) / max(np.percentile(rgb, 99.5), 1) * 255
    hag = height_above_ground(xyz, cls)      # own measure: the pipeline's height is too low where ground sits on a roof
    use = np.flatnonzero(np.isin(cls, VEG + (BLD,) + OTHER) & (hag >= MIN_H))
    if use.size < 5000:
        rep["skipped"] = "too few raised points"
        return cls.copy(), None, rep
    inv, cnt = voxels(xyz, use)
    n = len(cnt)
    mean = lambda v: np.bincount(inv, weights=v[use].astype(np.float64), minlength=n) / cnt
    C = np.column_stack([mean(xyz[:, i]) for i in range(3)])
    H = mean(hag)
    col = np.column_stack([mean(rgb[:, i]) for i in range(3)])
    sp = None if spt is None else np.column_stack([mean(np.nan_to_num(spt[:, i])) for i in range(spt.shape[1])])
    is_b = mean((cls == BLD).astype(np.float32))
    is_o = mean(np.isin(cls, OTHER).astype(np.float32))
    log(f"{n:,} voxels, {time.time() - t0:.0f} s")
    X1, n1, tree = shape_features(C, H, cnt)
    X2, n2, nb = look_features(col, sp, tree, C)
    log(f"features ready, {time.time() - t0:.0f} s")
    # teacher: class, all neighbours and colour agree
    near = is_b[nb].mean(1)
    clean = is_o[nb].max(1) == 0                      # unclassified and fence points teach nothing
    green = X2[:, n2.index("excess_green_near")]
    tb, tv = (is_b > .5) & (near > .97) & (green < 8) & clean, (is_b < .5) & (near < .03) & (green > 15) & clean
    rep["teacher_first"] = [int(tb.sum()), int(tv.sum())]
    if min(tb.sum(), tv.sum()) < 2000:
        rep["skipped"] = "too few sure points of one kind to learn from"
        return cls.copy(), None, rep
    fold = squares(C)
    rng = np.random.default_rng(1)
    # first round finds teacher points that shape clearly contradicts; second round learns without them
    p1, _ = learn(X1, tb, tv, 60, fold, rng)
    s1 = p1[nb].mean(1)
    tb2, tv2 = tb & (s1 > .3), tv & (s1 < .7)
    rep["teacher_dropped"] = [int((tb & ~tb2).sum()), int((tv & ~tv2).sum())]
    p1, g1 = learn(X1, tb2, tv2, 150, fold, rng)
    p2, g2 = learn(X2, tb2, tv2, 100, fold, rng)
    leaf = (green > 15) & (X2[:, n2.index("green_share_near")] >= X2[:, n2.index("red_share_near")])
    unclear = ~leaf & (green >= 8)
    if COLOUR_FROM_SHAPE and unclear.any():
        # yellow, brown and faintly green points: whether that is a plant colour in this file is told by shape, not by
        # a fixed idea of green. A colour that sits on smooth surfaces here (awning, moss, sheet roof) is not a plant
        sh = p1[nb].mean(1)
        lb, lv = (rng.permutation(np.flatnonzero(m & (is_o == 0)))[:4 * MAX_TRAIN] for m in (sh > .9, sh < .1))
        if min(len(lb), len(lv)) >= 2000:
            i = np.r_[lb, lv]
            y = np.r_[np.ones(len(lb)), np.zeros(len(lv))]
            w = np.r_[np.full(len(lb), .5 / len(lb)), np.full(len(lv), .5 / len(lv))] * len(i)
            m2 = lgb.train({**P, "num_leaves": 15, "min_data_in_leaf": 100}, lgb.Dataset(X2[i], y, weight=w), 150)
            p2 = np.where(unclear, m2.predict(X2), p2).astype(np.float32)
            rep["unclear_colour"] = int(unclear.sum())
    rep["agree_with_teacher"] = {k: [round(float((p[tb2] > .5).mean()), 4), round(float((p[tv2] < .5).mean()), 4)] for k, p in (("shape", p1), ("look", p2))}
    rep["uses_most"] = {"shape": [n1[i] for i in np.argsort(-g1)[:6]], "look": [n2[i] for i in np.argsort(-g2)[:6]]}
    lo = lambda p: np.log(np.clip(p, .02, .98) / np.clip(1 - p, .02, .98))
    s = (lo(p1) + lo(p2)) / 2
    for _ in range(3):                                # neighbours decide together
        s = s[nb].mean(1)
    pf = 1 / (1 + np.exp(-s))
    new = np.where(pf > sure, 1, np.where(pf < 1 - sure, 0, -1))[inv]
    out = cls.copy()
    old_b, old_o = cls[use] == BLD, np.isin(cls[use], OTHER)
    to_b, to_v = use[(new == 1) & ~old_b & ~old_o], use[(new == 0) & old_b]
    # a new building has to join one or be at least 6 m2 itself (lamp posts, bin lids are not houses)
    c = 0.5
    ij = np.floor(xyz[:, :2] / c).astype(int)
    img = np.zeros(tuple(ij.max(0) + 1), bool)
    img[ij[to_b, 0], ij[to_b, 1]] = True
    joined = img.copy()
    joined[ij[cls == BLD, 0], ij[cls == BLD, 1]] = True
    lab, nj = ndimage.label(joined, np.ones((3, 3)))
    ok = np.bincount(lab.ravel()) * c * c >= 6.0
    # ... and one standing alone must not be leaf green (trimmed hedges, dense dark crowns)
    old_there = np.bincount(lab.ravel(), weights=(joined & ~img).ravel(), minlength=nj + 1) > 0
    l_b = lab[ij[to_b, 0], ij[to_b, 1]]
    leafy = np.bincount(l_b, weights=leaf[inv[(new == 1) & ~old_b & ~old_o]], minlength=nj + 1) / np.maximum(np.bincount(l_b, minlength=nj + 1), 1)
    ok &= old_there | (leafy < .5) | (not COLOUR_FROM_SHAPE)
    ok[0] = False
    keep = ok[lab[ij[to_b, 0], ij[to_b, 1]]]
    rep["small_ignored"] = int((~keep).sum())
    to_b = to_b[keep]
    out[to_b] = BLD
    out[to_v] = np.where(hag[to_v] < C_.VEG_MED_MAX_HAG, 4, 5)
    # whole unclassified / fence blocks at roof height
    size = tuple(ij.max(0) + 1)
    paint = lambda q: np.bincount(ij[q, 0] * size[1] + ij[q, 1], minlength=size[0] * size[1]).reshape(size) > 0
    q = use[old_o & (hag[use] >= BLOCK_H)]
    k = int(round(BLOCK_WIDE / c))
    wide = ndimage.binary_opening(np.pad(ndimage.binary_closing(np.pad(paint(q), 2), np.ones((3, 3))), k), np.ones((k, k)))[k + 2:-k - 2, k + 2:-k - 2]
    lab, nl = ndimage.label(wide, np.ones((3, 3)))
    bl = np.zeros(0, np.int64)
    if nl:
        pt = use[old_o]
        l_pt = lab[ij[pt, 0], ij[pt, 1]]
        m = np.maximum(np.bincount(l_pt, minlength=nl + 1), 1)
        roofish = np.bincount(l_pt, weights=p1[inv[old_o]], minlength=nl + 1) / m
        gr = np.bincount(l_pt, weights=green[inv[old_o]], minlength=nl + 1) / m
        beside = np.zeros(nl + 1, bool)
        beside[np.unique(lab[ndimage.binary_dilation(paint(np.flatnonzero(out == BLD)), np.ones((3, 3)))])] = True
        a_m2 = np.bincount(lab.ravel(), minlength=nl + 1) * c * c
        ok = (a_m2 >= np.where(beside, BLOCK_M2[0], BLOCK_M2[1])) & (roofish >= BLOCK_SURE) & (gr < 15)
        ok[0] = False
        bl = pt[ok[l_pt]]
        out[bl] = BLD
        rep["blocks"] = [{"x": round(float(np.mean(i[0]) * c), 1), "y": round(float(np.mean(i[1]) * c), 1), "m2": round(float(a_m2[j]), 1),
                          "shape": round(float(roofish[j]), 2), "taken": bool(ok[j])}
                         for j in np.argsort(-a_m2[1:])[:15] + 1 for i in [np.nonzero(lab == j)]]
    rep.update(blocks_to_building=len(bl), to_building=len(to_b), to_vegetation=len(to_v), seconds=round(time.time() - t0, 1))
    return out, {"use": use, "inv": inv, "shape": p1, "look": p2, "final": pf}, rep


def apply_fuser(ctx, cls: np.ndarray) -> np.ndarray:
    """The pipeline step. Never stops a run: whatever is missing, the result so far is kept and the report says why."""
    F, rep = C_.SELF_FUSER, {}
    ctx.reports["self_fuser"] = rep
    if not F["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        rep["skipped"] = "off, not drone data or no colour"
        return cls
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError) as exc:
        rep["skipped"] = f"lightgbm is not usable here: {exc}"
        logger.warning("Self fuser: %s", rep["skipped"])
        return cls
    from sptin_v4.vegetation.veg_engine import spt_tree_trust
    spt_tree_trust(ctx)
    keys = ("dales_veg", "dales_building", "dales_car", "dales_fence", "dales_struct")
    use_spt = ctx.reports["spt_tree_trust"].get("trusted") and all(k in ctx.probs for k in keys)
    spt = np.column_stack([np.asarray(ctx.probs[k], np.float32) for k in keys]) if use_spt else None
    try:
        out, _, r = fuse(ctx.xyz, ctx.rgb, cls, spt, F["sure"], logger.info)
    except Exception as exc:  # noqa: BLE001
        rep["skipped"] = f"failed: {exc!r}"
        logger.exception("Self fuser failed, result so far kept")
        return cls
    rep.update(r, spt_used=bool(use_spt))
    logger.info("Self fuser: %s", rep)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cloud")
    ap.add_argument("--classes", required=True, help=".npy, one class per point in file order, or a classified las/laz")
    ap.add_argument("--spt", help=".npy, one row per point")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sure", type=float, default=0.85)
    a = ap.parse_args()
    import laspy
    las = laspy.read(a.cloud)
    cl = np.load(a.classes) if a.classes.endswith(".npy") else np.asarray(laspy.read(a.classes).classification)
    if len(cl) != len(las.points):
        raise SystemExit("classes and cloud have different numbers of points")
    res, _, rp = fuse(np.asarray(las.xyz), np.c_[las.red, las.green, las.blue], np.asarray(cl).astype(np.uint8),
                      np.load(a.spt, mmap_mode="r") if a.spt else None, a.sure)
    np.save(a.out, res)
    print(json.dumps(rp, indent=1))
