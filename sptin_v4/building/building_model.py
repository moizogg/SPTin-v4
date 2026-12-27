"""Buildings the rules missed, and plants mixed up with ground, put right by a small trained model. Very last step,
drone data with colour only.

The model (LightGBM, sptin_v4/models/building_model.txt.gz) was trained on public drone clouds labelled by people; see
sptin_v4/models/README.md for the data, its licence and the scores. It sees shape at five sizes, height above the low
points around and colour, and gives every 0.25 m cell a share for ground, plant, building and other. Two things change:
  buildings are ADDED: unclassified, vegetation and fence points of whole objects that sptin_v4/building/object_judge.py calls
  a building (without the judge: where the model is sure and the patch is big and wide)
  ground becomes vegetation where the model is very sure and it stands clear of the ground, low vegetation becomes ground
Buildings that are already there, wires, towers and poles stay as they are.
To train again with more examples: dev/train_building_model.py. Switch: BUILDING_MODEL in config.py.
"""
from __future__ import annotations

import gzip
import logging
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sptin_v4 import config as C_
from sptin_v4.self_fuser import height_above_ground

logger = logging.getLogger("sptin_v4")

MODEL = Path(__file__).resolve().parent.parent / "models" / "building_model.txt.gz"
VOX = 0.25                            # m, one decision per cell
SIZES = (0.25, 0.5, 1.0, 2.0, 4.0)    # m, the cloud thinned to these cells, shape of 16 neighbours at each
K = 16
TILE, EDGE = 150.0, 25.0              # m, big clouds go through in tiles that see this far past their border
FREE = (1, 3, 4, 5, 20)


def cells(x, s):
    q = np.floor((x - x.min(0)) / s).astype(np.int64)
    d = q.max(0) + 1
    _, inv, cnt = np.unique((q[:, 0] * d[1] + q[:, 1]) * d[2] + q[:, 2], return_inverse=True, return_counts=True)
    return inv.ravel(), cnt


def mean(inv, cnt, v):
    return np.bincount(inv, weights=np.asarray(v, np.float64), minlength=len(cnt)) / cnt


def even_colour(rgb):
    """Colour scaled so that the brightest 1 % is 1, whatever the file's range."""
    rgb = np.asarray(rgb, np.float32)
    return np.clip(rgb / max(float(np.percentile(rgb[::20], 99)), 1e-6), 0, 1.2)


def features(C, col):
    """C: cell centres, col: their even colours. Returns features, their names and the neighbours of each cell."""
    F, N, nb0 = [], [], None
    for s in SIZES:
        P = C
        if s > SIZES[0]:
            i, c = cells(C, s)
            P = np.column_stack([mean(i, c, C[:, j]) for j in range(3)])
        T, n = cKDTree(P), len(P)
        k = min(K, n)
        E = np.zeros((n, 8), np.float32)
        for a in range(0, n, 100000):
            p = P[a:a + 100000]
            Q = P[T.query(p, k=k, workers=-1)[1].reshape(len(p), k)].astype(np.float32)
            D = Q - Q.mean(1, keepdims=True)
            w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", D, D) / k)
            w = np.sqrt(np.maximum(w, 0))
            t = w[:, 2] + 1e-6
            E[a:a + 100000] = np.column_stack([
                w[:, 0] / t, (w[:, 1] - w[:, 0]) / t, (w[:, 2] - w[:, 1]) / t, np.abs(v[:, 2, 0]), w[:, 0] / s,
                np.abs(v[:, 2, 2]), (p[:, 2] - Q[:, :, 2].min(1)) / s, (Q[:, :, 2].max(1) - p[:, 2]) / s])
        if s == SIZES[0]:
            F.append(E)
            nb0 = T.query(C, k=k, workers=-1)[1].reshape(len(C), k)
        else:
            m = min(3, n)
            F.append(E[T.query(C, k=m, workers=-1)[1].reshape(len(C), m)].mean(1))
        N += [f"{q}_{s}" for q in ("scatter", "planar", "line", "upright", "rough", "rise", "above", "below")]
    # height above the low points around, in growing windows; needs no ground classes
    xy = C[:, :2] - C[:, :2].min(0)
    ij = np.floor(xy).astype(int)
    shp = tuple(ij.max(0) + 1)
    lo, hi = np.full(shp, np.inf), np.full(shp, -np.inf)
    np.minimum.at(lo, (ij[:, 0], ij[:, 1]), C[:, 2])
    np.maximum.at(hi, (ij[:, 0], ij[:, 1]), C[:, 2])
    near = tuple(ndimage.distance_transform_edt(~np.isfinite(lo), return_distances=False, return_indices=True))
    lo, hi = ndimage.median_filter(lo[near], 3), hi[near]
    H = []
    for w in (3, 7, 15, 31, 61):
        r = ndimage.uniform_filter(ndimage.minimum_filter(lo, w), w)
        H.append(np.clip(C[:, 2] - ndimage.map_coordinates(r, (xy - .5).T, order=1, mode="nearest"), -5, 40))
        N.append(f"height_{w}")
    for w in (3, 9):
        H.append((ndimage.maximum_filter(hi, w) - ndimage.minimum_filter(lo, w))[ij[:, 0], ij[:, 1]])
        N.append(f"spread_{w}")
    H.append(hi[ij[:, 0], ij[:, 1]] - C[:, 2])
    N.append("under_top")
    F.append(np.column_stack(H))
    s = col.sum(1) + 1e-3
    b = np.column_stack([(2 * col[:, 1] - col[:, 0] - col[:, 2]) / s, col[:, 0] / s, col[:, 2] / s, s / 3]).astype(np.float32)
    i, c = cells(C, 2.0)
    F += [b, b[nb0].mean(1), b[nb0][:, :, [0, 3]].std(1), np.column_stack([mean(i, c, b[:, j])[i] for j in range(4)])]
    N += ["green", "red", "blue", "bright", "green_n", "red_n", "blue_n", "bright_n", "green_sd", "bright_sd",
          "green_2m", "red_2m", "blue_2m", "bright_2m"]
    return np.column_stack(F).astype(np.float32), N, nb0


def smooth(p, nb):
    """Neighbours decide together."""
    p = np.log(np.clip(p, .01, 1)).astype(np.float32)
    for _ in range(3):
        p = p[nb].mean(1)
    p = np.exp(p)
    return p / p.sum(1, keepdims=True)


def cell_share(xyz, rgb, booster, extra=(), log=logger.info):
    """Share for ground, plant, building and other, per cell. Returns the cell of each point, the cells' centres (from the
    lowest corner of the file), the shares and the features named in extra."""
    xyz = xyz - xyz.min(0)
    inv, cnt = cells(xyz, VOX)
    C = np.column_stack([mean(inv, cnt, xyz[:, j]) for j in range(3)])
    col = even_colour(rgb)
    col = np.column_stack([mean(inv, cnt, col[:, j]) for j in range(3)])
    size = C[:, :2].max(0)
    n = np.maximum(1, np.ceil(size / TILE).astype(int))
    step = size / n
    out, more, done, t0 = np.zeros((len(C), 4), np.float32), np.zeros((len(C), len(extra)), np.float32), 0, time.time()
    home = np.minimum((C[:, :2] / np.maximum(step, 1e-9)).astype(int), n - 1)
    for a in range(n[0]):
        for b in range(n[1]):
            mine = (home[:, 0] == a) & (home[:, 1] == b)
            if mine.any():
                lo, hi = np.array([a, b]) * step - EDGE, np.array([a + 1, b + 1]) * step + EDGE
                see = np.flatnonzero((C[:, :2] >= lo).all(1) & (C[:, :2] <= hi).all(1))
                X, names, nb = features(C[see], col[see])
                p = smooth(booster.predict(X), nb)
                out[see[mine[see]]] = p[mine[see]]
                more[see[mine[see]]] = X[mine[see]][:, [names.index(e) for e in extra]]
            done += 1
            if n.prod() > 1:
                log(f"building model: part {done} of {n.prod()}, {time.time() - t0:.0f} s")
    return inv, C, out, more


def add_buildings(xyz, cls, share, F):
    """Sure points become building where they form a patch that is big enough and wide, not a line."""
    c = 0.5
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / c).astype(int)
    shp = tuple(ij.max(0) + 1)
    new = np.isin(cls, FREE) & (share > F["sure"])
    img, old = np.zeros(shp, bool), np.zeros(shp, bool)
    img[ij[new, 0], ij[new, 1]] = True
    b = cls == 6
    old[ij[b, 0], ij[b, 1]] = True
    lab, n = ndimage.label(img, np.ones((3, 3)))
    k = int(round(F["wide_m"] / c))
    core = ndimage.binary_opening(np.pad(img | old, k), np.ones((k, k)))[k:-k, k:-k]
    area = np.bincount(lab.ravel(), minlength=n + 1)
    wide = np.bincount(lab.ravel(), weights=core.ravel(), minlength=n + 1) / np.maximum(area, 1)
    ok = (area * c * c >= F["min_m2"]) & (wide > F["min_wide_share"])
    ok[0] = False
    new &= ok[lab[ij[:, 0], ij[:, 1]]]
    out = cls.copy()
    out[new] = 6
    return out, new, int(ok.sum())


def ground_or_plant(xyz, cls, share, F):
    """Ground that is really plants and the other way round. Height is measured from the ground that is not in doubt."""
    g, v = share[:, 0], share[:, 1]
    veg, gr = np.isin(cls, (3, 4, 5)), cls == 2
    base = (gr & (v <= .5)) | (veg & (g > F["ground_sure"]))
    out = cls.copy()
    if not base.any():
        return out, 0, 0
    h = height_above_ground(xyz, np.where(base, 2, 1))
    up = gr & (v > F["plant_sure"]) & (h > F["plant_min_h"])
    down = veg & (g > F["ground_sure"]) & (h < F["ground_max_h"])
    out[up] = np.where(h[up] < C_.VEG_LOW_MAX_HAG, 3, np.where(h[up] < C_.VEG_MED_MAX_HAG, 4, 5))
    out[down] = 2
    return out, int(up.sum()), int(down.sum())


def apply_building_model(ctx, cls: np.ndarray) -> np.ndarray:
    """The pipeline step. Never stops a run: whatever is missing, the result so far is kept and the report says why."""
    F, J, rep, t0 = C_.BUILDING_MODEL, C_.OBJECT_JUDGE, {}, time.time()
    ctx.reports["building_model"] = rep
    if not F["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        rep["skipped"] = "off, not drone data or no colour"
        return cls
    try:
        import lightgbm as lgb
        from sptin_v4.building import object_judge as oj
        booster = lgb.Booster(model_str=gzip.decompress(MODEL.read_bytes()).decode())
        inv, C, p, extra = cell_share(ctx.xyz, ctx.rgb, booster, oj.EXTRA)
        share, out = p[inv], None
        if J["enabled"] and oj.MODEL.exists():
            try:
                yes, jr, state = oj.judge(C, p, extra, oj.outline_raster(ctx, C), oj.load(), J["yes"])
                new = yes[inv] & np.isin(cls, FREE)
                out, patches = np.where(new, 6, cls).astype(cls.dtype), jr["buildings"]
                rep["object_judge"] = jr
                ctx.judge = {"inv": inv, "p": p, **state}          # for sptin_v4/building/doubts.py
            except Exception as exc:  # noqa: BLE001
                rep["object_judge"] = {"skipped": f"not run: {exc!r}"}
                logger.warning("Object judge skipped, the simpler rule decides: %r", exc)
        if out is None:
            out, new, patches = add_buildings(ctx.xyz, cls, share[:, 2], F)
        out, up, down = ground_or_plant(ctx.xyz, out, share, F)
    except Exception as exc:  # noqa: BLE001
        rep["skipped"] = f"not run: {exc!r}"
        logger.warning("Building model skipped, result so far kept: %r", exc)
        return cls
    v, n = np.unique(cls[new], return_counts=True)
    rep.update(to_building=int(new.sum()), patches=patches, ground_to_vegetation=up, vegetation_to_ground=down, was={int(a): int(b) for a, b in zip(v, n)}, seconds=round(time.time() - t0, 1))
    logger.info("Building model: %s", rep)
    return out
