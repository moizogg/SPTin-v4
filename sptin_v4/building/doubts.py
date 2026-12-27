"""Buildings a person should look at: everything the object judge is not sure about, with pictures.

Written next to the result as doubts.npz; tools/check_buildings.py makes the check page from it and puts the answers into
the result. Nothing here changes a class. Two rounds:
  1  the judge is unsure or disagrees with the result, or the building map has a house where the result has none
  2  other raised things that are no plants. Nearly all are walls, cars and stacks, a few are small sheds nobody noticed
Switch: DOUBTS in config.py.
"""
from __future__ import annotations

import io
import json
import logging
import os

import numpy as np
from scipy import ndimage as nd

from sptin_v4 import config as C_
from sptin_v4.building import object_judge as oj
from sptin_v4.building.building_model import FREE, VOX

logger = logging.getLogger("sptin_v4")
FILE = "doubts.npz"
NEVER = (14, 15, 17)                 # wires, towers and bridges are not asked about
KEEP3D, AROUND3D = 2800, 2000        # points in the 3D picture, of the object and around it


def _open(m):
    return nd.binary_opening(np.pad(m, 2), np.ones((3, 3)))[2:-2, 2:-2]


def _parts(L):
    for j, s in enumerate(nd.find_objects(L), start=1):
        if s is not None:
            yield j, s, L[s] == j


def find(G, loose, mapped, models, now, never, F):
    """Label image of the doubtful objects and one line per object. now: cells that are building in the result."""
    item, rows = np.zeros(now.shape, np.int32), []

    def add(s, o, part, kind, sure):
        area = int(o.sum()) * oj.CELL ** 2
        if (item[s] > 0)[o].mean() < .5 and never[s][o].mean() < .5:
            rows.append({"part": part, "kind": kind, "sure": None if sure is None else round(float(sure), 3),
                         "building": bool(now[s][o].mean() > .5), "m2": round(area, 1)})
            item[s] = np.where(o & (item[s] == 0), len(rows), item[s])

    lo, hi = F["unsure"]
    L, ids, sure = loose
    v = dict(zip(ids, sure))
    for j, s, o in _parts(L):
        if j in v and (lo < v[j] < hi or (v[j] >= hi and now[s][o].mean() <= .5)):
            add(s, o, 1, "marked", v[j])
    L = nd.label(_open(now))[0]
    v = dict(zip(*oj.answers(G, L, mapped, models, np.random.default_rng(0))))
    for j, s, o in _parts(L):
        if j in v and v[j] < hi:
            add(s, o, 1, "marked", v[j])
    if mapped is not None:
        for _, s, o in _parts(nd.label(_open(mapped & (G["height"] > 1.5) & ~now))[0]):
            if o.sum() * oj.CELL ** 2 >= F["map_min_m2"]:
                add(s, o, 1, "map", None)
    rest = (G["height"] > F["rest_min_h"]) & (G["plant"] < F["rest_max_plant"]) & ~now & np.isfinite(G["z"])
    L = nd.label(_open(rest))[0]
    v = dict(zip(*oj.answers(G, L, mapped, models, np.random.default_rng(0))))
    for j, s, o in _parts(L):
        if o.sum() * oj.CELL ** 2 >= F["rest_min_m2"] and v.get(j, 0) > lo:
            add(s, o, 2, "raised", v[j])
    return item, rows


def _outline(m, to_px):
    """Border of a footprint as closed lines in picture coordinates."""
    from skimage.measure import approximate_polygon, find_contours
    out = []
    for c in find_contours(np.pad(m, 1).astype(float), .5):
        c = approximate_polygon(c - 1, .6)
        if len(c) > 3:
            out.append(np.round(to_px((c + .5) * oj.CELL), 1).ravel().tolist())
    return out


def _picture(x, rgb, lo, size, px):
    """What is seen from above, as a JPEG."""
    from PIL import Image
    q = ((x[:, :2] - lo) / size * px).astype(int).clip(0, px - 1)
    o = np.argsort(x[:, 2], kind="stable")
    im, seen = np.full((px, px, 3), 128, np.uint8), np.zeros((px, px), bool)
    im[px - 1 - q[o, 1], q[o, 0]] = rgb[o]
    seen[px - 1 - q[:, 1], q[:, 0]] = True
    d, i = nd.distance_transform_edt(~seen, return_indices=True)
    im = np.where((d < 7)[:, :, None], im[i[0], i[1]], im)
    b = io.BytesIO()
    Image.fromarray(im).save(b, "JPEG", quality=74)
    return np.frombuffer(b.getvalue(), np.uint8)


def _solid(x, rgb, mine, mid, ground, rng):
    """Points for the turning picture, object first: x y z in cm and the colour, 8 bytes each."""
    a, b = np.flatnonzero(mine), np.flatnonzero(~mine)
    a, b = (rng.permutation(v)[:n] for v, n in ((a, KEEP3D), (b, AROUND3D)))
    i = np.r_[a, b]
    c = rgb[i].astype(np.uint16)
    out = np.zeros((len(i), 4), "<i2")
    out[:, :3] = np.clip((x[i] - [*mid, ground]) * 100, -32000, 32000)
    out[:, 3] = ((c[:, 0] >> 3) << 11 | (c[:, 1] >> 2) << 5 | c[:, 2] >> 3).astype("<u2").view("<i2")
    return out, len(a)


def save_doubts(ctx, cls):
    F, J = C_.DOUBTS, ctx.judge
    path = os.path.join(ctx.out_dir, FILE)
    if os.path.exists(path):
        os.remove(path)
    if not F["enabled"] or J is None:
        ctx.reports["doubts"] = "off" if not F["enabled"] else "none: the object judge did not run (drone data with colour only)"
        return False
    G, inv, p, n = J["G"], J["inv"], J["p"], len(J["p"])
    ij, shp = G["ij"], G["z"].shape
    at = ij[inv]
    lo = ctx.xyz.min(0)
    top = (ctx.xyz[:, 2] - lo[2]) > G["z"][at[:, 0], at[:, 1]] - .4
    q = np.ravel_multi_index(at[top].T, shp)
    seen = np.maximum(np.bincount(q, minlength=G["z"].size), 1)

    def share(m):
        return (np.bincount(q, weights=m[top], minlength=G["z"].size) / seen).reshape(shp) > .5

    now = share(cls == 6)
    item, rows = find(G, J["loose"], J["mapped"], J["models"], now, share(np.isin(cls, NEVER)), F)
    ctx.reports["doubts"] = {"to_check": sum(r["part"] == 1 for r in rows), "second_round": sum(r["part"] == 2 for r in rows)}
    if not rows:
        return True
    d, near = nd.distance_transform_edt(item == 0, return_indices=True)
    wide = np.where(d <= 1, item[near[0], near[1]], 0)          # half a metre around, for the walls below a roof edge
    m = np.where(top, item[at[:, 0], at[:, 1]], 0)
    for k, v in enumerate(nd.median(ctx.hag, m, np.arange(1, len(rows) + 1))):
        rows[k]["high"] = round(max(float(v), 0), 1)
    # what would change, per 0.25 m cell: which cells become building after a yes, and what the others become after a no
    cell_item = wide[ij[:, 0], ij[:, 1]]
    hag = np.bincount(inv, weights=ctx.hag, minlength=n) / np.bincount(inv, minlength=n)
    kind = np.array([False] + [r["kind"] == "marked" for r in rows])[cell_item]
    yes = np.where(kind, p[:, 2] > oj.CUTS[0], hag > .5)
    what = p[:, [0, 1, 3]].argmax(1)
    plant = np.where(hag < C_.VEG_LOW_MAX_HAG, 3, np.where(hag < C_.VEG_MED_MAX_HAG, 4, 5))
    no = np.where(what == 1, plant, np.where((what == 0) & (hag < 1), 2, 1))
    has = np.bincount(inv, weights=cls == 6, minlength=n) > 0
    free = np.bincount(inv, weights=np.isin(cls, FREE), minlength=n) > 0
    # a no takes the walls around away only from a building, and never those of the house next to it
    was = np.array([False] + [r["building"] for r in rows])[cell_item]
    other = _open(now) & (item == 0)
    parts = nd.label(_open(now))[0]
    own = np.zeros(int(parts.max()) + 1, bool)
    own[np.unique(parts[item > 0])] = True
    other &= ~own[parts]
    beside = nd.binary_dilation(other)[ij[:, 0], ij[:, 1]]
    inside = item[ij[:, 0], ij[:, 1]] > 0
    has &= inside | (was & ~beside)
    use = (cell_item > 0) & (has | (yes & free))
    first = np.zeros(n, np.int64)
    first[inv] = np.arange(ctx.n)
    vox = np.floor((ctx.xyz[first[use]] - lo) / VOX).astype(np.int32)
    # pictures
    rng, order = np.random.default_rng(0), np.argsort(ctx.xyz[:, 0], kind="stable")
    xs, base = ctx.xyz[order, 0], lo[:2]
    jpg, solid, px = [], [], F["picture_px"]
    for k, s, o in _parts(item):
        r = rows[k - 1]
        a, b = (base + np.array([s[0].start, s[1].start]) * oj.CELL), (base + np.array([s[0].stop, s[1].stop]) * oj.CELL)
        mid, half = (a + b) / 2, max(float((b - a).max()) / 2 + 8, 14)
        w = order[np.searchsorted(xs, mid[0] - half):np.searchsorted(xs, mid[0] + half)]
        w = w[np.abs(ctx.xyz[w, 1] - mid[1]) < half]
        if len(w) > 700000:
            w = w[rng.random(len(w)) < 700000 / len(w)]
        x, rgb = ctx.xyz[w], ctx.rgb[w]
        rgb = np.clip(rgb / max(float(np.percentile(rgb, 98)), 1) * 235, 0, 255).astype(np.uint8)
        jpg.append(_picture(x, rgb, mid - half, 2 * half, px))
        corner = np.array([s[0].start, s[1].start]) * oj.CELL + base
        r["line"] = _outline(o, lambda m: np.column_stack([(m[:, 0] + corner[0] - mid[0] + half), (half - m[:, 1] - corner[1] + mid[1])]) / (2 * half) * 100)
        inner = (np.abs(x[:, :2] - mid) < min(half, float((b - a).max()) / 2 + 6)).all(1)
        x, rgb, u = x[inner], rgb[inner], wide[at[w[inner], 0], at[w[inner], 1]] == k
        pts, r["mine"] = _solid(x, rgb, u, mid, float(np.percentile(x[:, 2], 2)), rng)
        solid.append(pts)
        r["at"], r["box"], r["window"] = [float(v) for v in mid], [float(v) for v in (*a, *b)], round(2 * half, 1)
    np.savez_compressed(path, rows=np.frombuffer(json.dumps(rows).encode(), np.uint8), origin=lo,
                        units=np.array([ctx.xy_unit_factor, ctx.z_unit_factor]),
                        vox=vox, vox_item=cell_item[use].astype(np.int32), vox_yes=(yes & free)[use], vox_no=np.where(has, no, 0)[use].astype(np.uint8),
                        jpg=np.concatenate(jpg), jpg_end=np.cumsum([len(j) for j in jpg]),
                        solid=np.concatenate(solid), solid_end=np.cumsum([len(j) for j in solid]))
    logger.info("Doubtful buildings: %s", ctx.reports["doubts"])
    return True
