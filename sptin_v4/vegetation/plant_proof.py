"""Vegetation has to prove it is a plant (drone data with colour), last step.

Colour used to be asked once per connected object: a green wood touching a house made everything grey on that
house (railings, awnings, walls, parked things) "green enough". Here it is asked locally. Vegetation without
green around it leaves the class: house parts become building, the rest class 1.

Real brown or bare trees are protected twice: the step only runs in files whose vegetation away from houses is
nearly all green, and a larger grey patch stays vegetation when its shape is that of a tree. What a tree looks
like is learned from the file itself (its surely green trees against its buildings, shape only, no colour), so
there is no outside data and nothing to label. Without enough examples of both, nothing is changed.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")
VEG = (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG)


def _voxels(X: np.ndarray, green: np.ndarray, size: float):
    """Per voxel over its 3x3x3 neighbourhood: share of green points and five shape features (NaN = too few)."""
    ijk = np.floor((X - X.min(0)) / size).astype(np.int64) + 1
    s1, s2 = int(ijk[:, 1].max()) + 2, int(ijk[:, 2].max()) + 2
    keys, inv = np.unique((ijk[:, 0] * s1 + ijk[:, 1]) * s2 + ijk[:, 2], return_inverse=True)
    m = len(keys)
    centre = (np.c_[keys // s2 // s1, keys // s2 % s1, keys % s2] - 0.5) * size + X.min(0)
    d = X - centre[inv]
    pairs = [(a, b) for a in range(3) for b in range(a, 3)]
    own = np.column_stack([np.bincount(inv, minlength=m), np.bincount(inv, weights=green, minlength=m)]
                          + [np.bincount(inv, weights=d[:, a], minlength=m) for a in range(3)]
                          + [np.bincount(inv, weights=d[:, a] * d[:, b], minlength=m) for a, b in pairs])
    tot = np.zeros_like(own, dtype=np.float64)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                want = keys + (i * s1 + j) * s2 + k
                at = np.minimum(np.searchsorted(keys, want), m - 1)
                hit = keys[at] == want
                o, t = own[at[hit]], np.array([i, j, k]) * size      # moments moved to this voxel's centre
                tot[hit, :2] += o[:, :2]
                tot[hit, 2:5] += o[:, 2:5] + o[:, :1] * t
                for q, (a, b) in enumerate(pairs):
                    tot[hit, 5 + q] += o[:, 5 + q] + o[:, 2 + a] * t[b] + o[:, 2 + b] * t[a] + o[:, 0] * t[a] * t[b]
    n = tot[:, 0]
    mean = tot[:, 2:5] / n[:, None]
    cov = np.empty((m, 3, 3))
    for q, (a, b) in enumerate(pairs):
        cov[:, a, b] = cov[:, b, a] = tot[:, 5 + q] / n - mean[:, a] * mean[:, b]
    w, v = np.linalg.eigh(cov)
    s = np.sqrt(np.maximum(w, 0.0))
    long = np.maximum(s[:, 2], 1e-3)
    F = np.column_stack([s[:, 0], s[:, 0] / long, (s[:, 1] - s[:, 0]) / long, np.abs(v[:, 2, 0]),
                         np.sqrt(np.maximum(cov[:, 2, 2], 0.0))])
    F[n < 8] = np.nan
    return inv, tot[:, 1] / n, np.column_stack([F, F ** 2])


def _learn(F: np.ndarray, tree: np.ndarray, bld: np.ndarray, n_max: int) -> np.ndarray:
    """Logistic regression on equally many tree and building voxels; tree probability for every voxel."""
    rng = np.random.default_rng(0)
    k = min(len(tree), len(bld), n_max)
    pick = np.r_[rng.choice(tree, k, replace=False), rng.choice(bld, k, replace=False)]
    y = np.r_[np.ones(k), np.zeros(k)]
    mu, sd = F[pick].mean(0), F[pick].std(0) + 1e-9
    A = np.column_stack([(F - mu) / sd, np.ones(len(F))])
    T, w = A[pick], np.zeros(A.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(T @ w, -30, 30)))
        g = T.T @ (y - p) - 1e-2 * w
        w += np.linalg.solve((T * (p * (1 - p) + 1e-6)[:, None]).T @ T + 1e-2 * np.eye(len(w)), g)
    return 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))


def require_plant_proof(ctx: PipelineContext, cls: np.ndarray) -> np.ndarray:
    from sptin_v4.vegetation.veg_engine import soft_green, spt_tree_trust
    K = C.PLANT_PROOF
    rep = {"ran": False, "to_building": 0, "to_unclassified": 0}
    ctx.reports["plant_proof"] = rep
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        return cls
    shape, res = ctx.grid.shape, ctx.grid.res
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    veg = np.isin(cls, VEG)
    bld = cls == C.CLS_BUILDING
    green = soft_green(ctx)
    count = lambda m: np.bincount(ctx.cell[m], minlength=shape[0] * shape[1]).reshape(shape)
    house = ndimage.binary_closing(np.pad(count(bld) > 0, 2), structure=np.ones((3, 3), bool))[2:-2, 2:-2]
    k = max(1, int(round(1.0 / res)))
    house = ndimage.binary_opening(house, structure=np.ones((2 * k + 1,) * 2, bool))
    dist, (iy, ix) = ndimage.distance_transform_edt(~house, return_indices=True)
    if not house.any():
        dist = np.full(shape, np.inf)
    dist = dist * res
    away = veg & (dist.ravel()[ctx.cell] > K["away_m"]) & (hag >= 2.0)
    rep["green_share_of_trees"] = round(float(green[away].mean()), 3) if away.any() else None
    if away.sum() < K["min_points"] or green[away].mean() < K["min_green_trees"]:
        rep["skipped"] = "trees are not reliably green in this file"
        return cls

    up = np.flatnonzero(~ctx.is_ground & (hag >= 0.3))
    inv, gshare, F = _voxels(ctx.xyz[up] - ctx.offset, green[up].astype(np.float64), K["voxel_m"])
    nv = len(gshare)
    n_all, n_veg, n_bld = (np.bincount(inv, weights=w, minlength=nv) for w in (np.ones(len(up)), veg[up], bld[up]))
    high = np.bincount(inv, weights=hag[up], minlength=nv) / n_all >= 1.0
    known = np.isfinite(F).all(1) & high
    tree = np.flatnonzero(known & (n_veg > 0.9 * n_all) & (gshare > K["sure_green"]))
    roof = np.flatnonzero(known & (n_bld > 0.9 * n_all) & (gshare < 0.3))
    rep["examples"] = [len(tree), len(roof)]
    if min(len(tree), len(roof)) < K["min_examples"]:
        rep["skipped"] = "too few sure trees or buildings to learn from"
        return cls
    ok = np.isfinite(F).all(1)
    score = np.full(nv, np.nan)
    score[ok] = _learn(np.nan_to_num(F), tree, roof, 8000)[ok]

    grey = np.zeros(ctx.n, bool)
    grey[up] = veg[up] & ~green[up] & (gshare[inv] < K["max_green"])
    comp, n = ndimage.label(count(grey) > 0, structure=np.ones((3, 3), int))
    if n == 0:
        rep["ran"] = True
        return cls
    area = np.bincount(comp.ravel(), minlength=n + 1) * res * res
    gi = np.flatnonzero(grey[up])
    gc = ctx.cell[up[gi]]
    p_of = comp.ravel()[gc]
    sc = score[inv[gi]]
    fin = np.isfinite(sc)
    ids = np.arange(n + 1)
    med = np.nan_to_num(ndimage.labeled_comprehension(sc[fin], p_of[fin], ids, np.median, float, 0.0))
    hi = ndimage.labeled_comprehension(hag[up[gi]], p_of, ids, lambda v: np.percentile(v, 90), float, 0.0)
    spt_tree_trust(ctx)
    pv = None
    if ctx.reports["spt_tree_trust"]["trusted"]:      # SPT proven on this file's trees: its firm "tree" counts too
        pv = np.asarray(ctx.probs["dales_veg"], np.float64)[up[gi]]
    like = med >= K["tree_score"]
    if pv is not None:
        like |= np.bincount(p_of, weights=pv, minlength=n + 1) / np.maximum(np.bincount(p_of, minlength=n + 1), 1) >= K["tree_spt"]
    is_tree = (like & (area >= K["tree_min_m2"]) & (hi >= 2.0))[comp]
    # large patches can hold both a brown tree and house clutter: judged by the average around each spot
    big = area > K["split_m2"]
    big[0] = False
    at_house = np.zeros(n + 1, bool)
    at_house[np.unique(comp[dist <= max(K["touch_m"], 1.5 * res)])] = True
    at_house[0] = False
    if big.any():
        def around(v, ok):
            use = ok & big[p_of]
            num = np.bincount(gc[use], weights=v[use], minlength=shape[0] * shape[1]).reshape(shape)
            den = np.bincount(gc[use], minlength=shape[0] * shape[1]).reshape(shape).astype(float)
            sig = K["around_m"] / res
            return ndimage.gaussian_filter(num, sig) / np.maximum(ndimage.gaussian_filter(den, sig), 1e-9)
        spot = around(sc, fin) >= K["tree_score"]
        if pv is not None:
            spot |= around(pv, np.ones(len(gi), bool)) >= K["tree_spt"]
        crowns, nc = ndimage.label(spot & big[comp], structure=np.ones((3, 3), int))
        m2 = np.bincount(crowns.ravel(), minlength=nc + 1) * res * res
        tall = np.zeros(shape[0] * shape[1])
        np.maximum.at(tall, gc, hag[up[gi]])
        tall = np.r_[0.0, ndimage.maximum(tall.reshape(shape), crowns, np.arange(1, nc + 1))] if nc else np.zeros(1)
        need = np.where(at_house[comp], K["crown_min_m2"], K["tree_min_m2"])
        is_tree = np.where(big[comp], (crowns > 0) & (m2[crowns] >= need) & (tall[crowns] >= 2.0), is_tree)
    rep["grey_trees_kept"] = int(ndimage.label(is_tree)[1])
    go = (area >= K["min_m2"])[comp] & (comp > 0) & ~is_tree

    take = grey & go.ravel()[ctx.cell]
    # house parts: patch touches a house, the spot reaches up like a wall or railing and not above the roof
    top = np.full(shape[0] * shape[1], -np.inf)
    np.maximum.at(top, ctx.cell[bld], ctx.xyz[bld, 2])
    # roof height next to the spot (a cell inside a house may hold no building point itself)
    top = ndimage.maximum_filter(top.reshape(shape), size=2 * max(1, int(round(1.0 / res))) + 1)
    roof_z = top[iy, ix].ravel()[ctx.cell]
    gtop = np.zeros(shape[0] * shape[1])
    np.maximum.at(gtop, ctx.cell[take], hag[take])
    part = take & at_house[comp.ravel()[ctx.cell]] & (dist.ravel()[ctx.cell] <= K["house_m"]) \
        & (gtop[ctx.cell] >= K["house_min_hag_m"]) & (hag >= 0.5) & (ctx.xyz[:, 2] <= roof_z + K["above_roof_m"])
    out = cls.copy()
    out[take] = C.CLS_UNCLASSIFIED
    out[part] = C.CLS_BUILDING
    rep.update(ran=True, to_building=int(part.sum()), to_unclassified=int((take & ~part).sum()))
    logger.info("Plant proof: %s", rep)
    return out
