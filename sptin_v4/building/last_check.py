"""Last step: false towers, crane arms and bridges.

False towers (drone data): a "tower" that touches a building and does not stick out of it is a piece of that building.
Next to street wires a roof corner can pass the tower test. It becomes building.

Bridges (class 17): a deck that you can reach from the ground without a step, long and narrow, that runs on into the
ground at one end at least and has lower ground on both long sides. A roof is never reached without a step at its
end while both sides fall away. Tested on 6 km2 of official Swiss city scan (swissSURFACE3D): no house taken for
a bridge; small and wide bridges are often left as building.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")


def _raster(cell, z, n, how=np.maximum, empty=-np.inf):
    out = np.full(n, empty)
    how.at(out, cell, z)
    return out


def false_towers(cell, z, cls, shape) -> np.ndarray:
    """Tower points that belong to a building."""
    n, tw = shape[0] * shape[1], np.flatnonzero(cls == C.CLS_TOWER)
    out = np.zeros(len(cls), bool)
    if not tw.size:
        return out
    b = cls == C.CLS_BUILDING
    roof = _raster(cell[b], z[b], n).reshape(shape)
    has = np.isfinite(roof)
    T = (np.bincount(cell[tw], minlength=n) > 0).reshape(shape)
    lab, k = nd.label(nd.binary_dilation(T, np.ones((3, 3))))
    pl = lab.ravel()[cell[tw]]
    for i, s in enumerate(nd.find_objects(lab), 1):
        s = tuple(slice(max(0, v.start - 3), v.stop + 3) for v in s)
        q = (lab[s] == i) & T[s]
        rim = nd.binary_dilation(q, np.ones((3, 3))) & ~q
        near = nd.binary_dilation(q, np.ones((5, 5))) & has[s]
        p = tw[pl == i]
        if near.any() and has[s][rim].mean() >= C.TOWER_ROOF_MIN_RIM \
                and np.percentile(z[p], 98) <= np.percentile(roof[s][near], 90) + C.TOWER_ROOF_MAX_TOP_M:
            out[p] = True
    return out


def _walkable(z, deck, ground, step):
    """Deck cells reached from a ground cell without a height step (ground cells do not link to each other)."""
    m = deck | ground
    idx = np.full(z.shape, -1)
    idx[m] = np.arange(m.sum())
    r, c = [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        ok = m[a] & m[b] & (np.abs(z[a] - z[b]) <= step) & ~(ground[a] & ground[b])
        r.append(idx[a][ok])
        c.append(idx[b][ok])
    r, c, n = np.concatenate(r), np.concatenate(c), int(m.sum())
    k = connected_components(coo_matrix((np.ones(len(r)), (r, c)), (n, n)), directed=False)[1]
    hit = np.zeros(n + 1, bool)
    hit[k[ground[m]]] = True
    out = np.zeros(z.shape, bool)
    out[m] = hit[k]
    return out & deck


def bridge_decks(z, build, ground, dtm, res) -> tuple[np.ndarray, list]:
    """``z`` top surface, ``build`` / ``ground`` masks, ``dtm`` lowest ground, all rasters of ``res`` metres."""
    if not build.any() or not ground.any():
        return np.zeros(z.shape, bool), []
    zs = nd.median_filter(z, 3)
    walk = _walkable(zs, build, ground, C.BRIDGE_STEP_M * res / 0.5)
    lab, _ = nd.label(nd.binary_opening(walk & (zs - dtm >= C.BRIDGE_MIN_H), iterations=max(1, round(.5 / res))), np.ones((3, 3)))
    gy, gx = np.nonzero(ground)
    tree, gz = cKDTree(np.c_[gy, gx] * res), z[gy, gx]
    out, rep = np.zeros(z.shape, bool), []
    for i, s in enumerate(nd.find_objects(lab), 1):
        m = lab[s] == i
        area = m.sum() * res * res
        if area < 25:
            continue
        P = (np.argwhere(m) + [s[0].start, s[1].start]) * res
        c = P.mean(0)
        u = np.linalg.svd((P - c).T @ (P - c))[0]
        q, Z = (P - c) @ u, zs[s][m]
        lo, hi = np.percentile(q[:, 0], [1, 99])
        le = hi - lo
        w = area / max(le, 1)
        if le < C.BRIDGE_MIN_LEN_M or w > C.BRIDGE_MAX_WIDTH_M or le / w < C.BRIDGE_MIN_RATIO:
            continue
        ends = []                                # ground at deck height 0 to 8 m past the end, over the deck's width
        for sg, e in ((-1, lo), (1, hi)):
            near, far = np.abs(q[:, 0] - e) < 4, np.abs(q[:, 0] - e) < 12
            if near.sum() < 3 or np.ptp(q[far, 0]) < 1:
                ends.append(0.0)
                continue
            slope = np.clip(np.polyfit(q[far, 0], Z[far], 1)[0], -.12, .12)
            wide = max(np.ptp(np.percentile(q[near, 1], [5, 95])), 1.5)
            t, y = np.meshgrid(np.arange(0, 8.1, .5), np.linspace(-.4, .4, 5) * wide + np.median(q[near, 1]))
            t = t.ravel()
            d, j = tree.query(c + np.c_[e + sg * t, y.ravel()] @ u.T, distance_upper_bound=.75 * max(1, res / .5))
            hit = np.isfinite(d)
            dz = gz[j[hit]] - (np.median(Z[near]) + slope * sg * (t[hit] + 2))
            ends.append(float((np.abs(dz) < .7).sum() / t.size))
        sides = []                               # 2.5 m beyond the edge the ground is lower and nothing goes on at deck height
        for sg in (-1, 1):
            v = []
            for tt in np.linspace(lo + .1 * le, hi - .1 * le, 25):
                b = np.abs(q[:, 0] - tt) < 1
                if not b.any():
                    continue
                y, x = ((c + u @ np.array([tt, sg * ((q[b, 1] * sg).max() + 2.5)])) / res).astype(int)
                if 0 <= y < z.shape[0] and 0 <= x < z.shape[1]:
                    top = np.median(Z[b])
                    v.append(top - dtm[y, x] > 1.8 and not (build[y, x] and abs(zs[y, x] - top) < 1.5))
            sides.append(float(np.mean(v)) if v else 0.0)
        rough = float(np.percentile(np.abs(Z - np.polyval(np.polyfit(q[:, 0], Z, 2), q[:, 0])), 80))
        ok = max(ends) >= C.BRIDGE_MIN_END and min(sides) >= C.BRIDGE_MIN_SIDES and rough < C.BRIDGE_MAX_ROUGH_M
        rep.append({"row_col": [int(v / res) for v in c], "length_m": round(float(le), 1), "width_m": round(float(w), 1),
                    "ends": [round(v, 2) for v in ends], "sides": [round(v, 2) for v in sides], "rough_m": round(rough, 2),
                    "bridge": bool(ok)})
        if ok:
            out[s] |= m
    return out & build, rep


def _bridge_points(xy, z, cls) -> tuple[np.ndarray, list]:
    res = C.BRIDGE_CELL_M
    lo = xy.min(0)
    W, H = (np.floor((xy.max(0) - lo) / res).astype(int) + 1)
    cell = np.floor((xy[:, 1] - lo[1]) / res).astype(np.int64) * W + np.floor((xy[:, 0] - lo[0]) / res).astype(np.int64)
    b, g, n = cls == C.CLS_BUILDING, cls == C.CLS_GROUND, int(W) * int(H)
    if min(W, H) < 5 or not b.any() or not g.any():
        return np.zeros(len(cls), bool), []
    zb, zg = (_raster(cell[k], z[k], n).reshape(H, W) for k in (b, g))
    low = _raster(cell[g], z[g], n, np.minimum, np.inf).reshape(H, W)
    build = np.isfinite(zb) & (zb >= zg)
    ground = np.isfinite(zg) & ~build
    near = nd.distance_transform_edt(~np.isfinite(low), return_distances=False, return_indices=True)
    dtm = nd.uniform_filter(nd.minimum_filter(low[tuple(near)], 5), 5)
    top = np.where(build, zb, np.where(ground, zg, dtm))
    deck, rep = bridge_decks(top, build, ground, dtm, res)
    if not deck.any():
        return np.zeros(len(cls), bool), rep
    # the edge and railing of the deck too: building points within 1 m, not far below or above the deck
    d, j = nd.distance_transform_edt(~deck, return_indices=True)
    r = cell[b]
    out = np.zeros(len(cls), bool)
    out[b] = (d.ravel()[r] * res <= 1.0) & (np.abs(z[b] - top[tuple(j)].ravel()[r]) <= C.BRIDGE_DECK_M)
    return out, rep


def apply_last_check(ctx, cls: np.ndarray) -> np.ndarray:
    cls = cls.copy()
    z = ctx.xyz[:, 2]
    if ctx.modality == "uav_photogrammetry" and C.TOWER_ROOF_CHECK:
        t = false_towers(ctx.cell, z, cls, ctx.grid.shape)
        cls[t] = C.CLS_BUILDING
        ctx.reports["towers_on_roofs"] = {"points_to_building": int(t.sum())}
    steel = getattr(ctx, "steel", None)
    if steel is not None:                        # crane arms found by the wire check: neither plant nor building
        steel = steel[np.isin(cls[steel], (C.CLS_LOW_VEG, C.CLS_MED_VEG, C.CLS_HIGH_VEG, C.CLS_BUILDING, C.CLS_FENCE))]
        cls[steel] = C.CLS_UNCLASSIFIED
        ctx.reports["crane_points"] = int(steel.size)
    if C.BRIDGE_ENABLED:
        m, rep = _bridge_points(ctx.xyz[:, :2], z, cls)
        cls[m] = C.CLS_BRIDGE
        ctx.reports["bridges"] = {"bridges": sum(r["bridge"] for r in rep), "points": int(m.sum()), "checked": rep[:25]}
        logger.info("Bridges: %d, %d points", ctx.reports["bridges"]["bridges"], int(m.sum()))
    return cls
