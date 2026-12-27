"""Is this whole object a building? The building model looks at 0.25 m cells, and up close the smooth dome of a tree in a
drone cloud looks like a roof. This step cuts what the model takes for building into whole objects, measures each one
(size and outline, how much of it lies on a few flat faces, the drop around it, colour, and whether a mapped building is
there) and lets a second small trained model decide. Nothing in here is a fixed rule for one kind of mistake.

The judge (sptin_v4/models/object_judge.txt.gz) learned from generated places and public drone clouds, see
sptin_v4/models/README.md. The building map only helps: the judge has learned that maps have gaps, and it works without one.
To train again: dev/train_object_judge.py. Switch: OBJECT_JUDGE in config.py.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

MODEL = Path(__file__).resolve().parent.parent / "models" / "object_judge.txt.gz"
JOIN = "\n=====\n"                   # between the models in the file, their answers are averaged
CELL = 0.5                           # m
CUTS = (0.3, 0.5, 0.7)               # an object is outlined loosely, normally and tightly, and judged each time
MIN_M2 = 4.0
EXTRA = ("green", "bright", "green_sd", "bright_sd", "height_31", "upright_1.0")     # wanted from the building model
NAMES = ["area", "fill", "solid", "edge", "p_mean", "p10", "p_plant", "p_sure", "p_rim", "h_med", "h10", "h90", "drop_med",
         "drop_10", "drop_share", "rms3", "rms5", "rms9", "rms5_75", "one", "two", "four", "one_w", "four_w", "green",
         "green_sd", "bright", "bright_sd", "green_cell_sd", "bright_cell_sd", "holes", "slope", "slope_sd", "up",
         "around_plant", "map"]


def rasters(C, p, E):
    """What the camera saw from above, on a 0.5 m grid. C: cell centres, p: their shares, E: the EXTRA features."""
    ij = np.floor((C[:, :2] - C[:, :2].min(0)) / CELL).astype(int)
    shp = tuple(ij.max(0) + 1)
    q, n = ij[:, 0] * shp[1] + ij[:, 1], shp[0] * shp[1]
    z = np.full(n, -np.inf)
    np.maximum.at(z, q, C[:, 2])
    top = C[:, 2] > z[q] - .4
    m = np.maximum(np.bincount(q[top], minlength=n), 1)

    def mean(v):
        return (np.bincount(q[top], weights=v[top], minlength=n) / m).reshape(shp)

    e = [mean(v) for v in E.T]
    return {"ij": ij, "z": np.where(np.isfinite(z), z, np.nan).reshape(shp), "build": mean(p[:, 2]), "plant": mean(p[:, 1]),
            "colour": e[:4], "height": e[4], "upright": e[5]}


def plane_fit(Z, w):
    """Distance of the surface from its own best plane in a window of w cells, and that plane."""
    ok = np.isfinite(Z)
    z = np.where(ok, Z, 0.)
    I, J = np.indices(Z.shape).astype(float) * CELL

    def u(a):
        return nd.uniform_filter(np.where(ok, a, 0.), w, mode="constant")

    n = np.maximum(u(1. * ok), 1e-6)
    mi, mj, mz = u(I) / n, u(J) / n, u(z) / n
    sii, sjj, sij = u(I * I) / n - mi * mi + 1e-6, u(J * J) / n - mj * mj + 1e-6, u(I * J) / n - mi * mj
    siz, sjz, szz = u(I * z) / n - mi * mz, u(J * z) / n - mj * mz, u(z * z) / n - mz * mz
    D = np.maximum(sii * sjj - sij ** 2, 1e-6)
    a, b = (siz * sjj - sjz * sij) / D, (sjz * sii - siz * sij) / D
    return np.sqrt(np.maximum(szz - a * siz - b * sjz, 0)), a, b, mi, mj, mz


def objects(G, cut):
    """Label image of the raised things the building model takes for building, thin bridges between them cut."""
    m = (G["build"] > cut) & (G["height"] > .8)
    L, n = nd.label(nd.binary_opening(np.pad(m, 2), np.ones((3, 3)))[2:-2, 2:-2])
    if n:       # what the cutting took goes to the object next to it
        d, i = nd.distance_transform_edt(L == 0, return_indices=True)
        g = m & (L == 0) & (d <= 2)
        L[g] = L[i[0][g], i[1][g]]
    return L, n


def _faces(z, ok, s, planes, i, rng):
    """Share of the object on its best 1, 2 and 4 planes, for a narrow and a wide tolerance."""
    a, b, mi, mj, mz = planes
    out = []
    for tol in (.15, .35):
        left, got = ok.copy(), []
        for _ in range(4):
            e = np.flatnonzero(left)
            if len(e) < 6:
                got.append(0)
                continue
            t = e[np.argsort(s[e])[:max(len(e) // 2, 1)]]
            t = rng.choice(t, min(40, len(t)), replace=False)
            off = np.abs(mz[t, None] + a[t, None] * (i[:, 0] * CELL - mi[t, None])
                         + b[t, None] * (i[:, 1] * CELL - mj[t, None]) - z[None])
            on = (off < tol) & left
            best = on.sum(1).argmax()
            got.append(on[best].sum())
            left &= ~on[best]
        out.append(np.cumsum(got) / ok.sum())
    return out[0][0], out[0][1], out[0][3], out[1][0], out[1][3]


def measure(G, L, mapped, rng):
    """One line of numbers (NAMES) per object, and the label of each."""
    from skimage.measure import regionprops
    Z = G["z"]
    R3, R5, R9 = (plane_fit(Z, w) for w in (3, 5, 9))
    low = nd.minimum_filter(np.where(np.isfinite(Z), Z, np.inf), 5)
    turns = [(np.cos(a), np.sin(a)) for a in np.deg2rad(np.arange(0, 90, 5))]
    F, ids = [], []
    for q in regionprops(L):
        i = q.coords
        I = (i[:, 0], i[:, 1])
        z = Z[I]
        ok = np.isfinite(z)
        if len(i) * CELL ** 2 < MIN_M2 or ok.sum() < 8:
            continue
        b = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in q.slice)
        m = L[b] == q.label
        rim, ring = m & ~nd.binary_erosion(m), nd.binary_dilation(m, iterations=2) & ~m
        d = (Z[b] - low[b])[rim]
        d = d[np.isfinite(d)] if np.isfinite(d).any() else np.zeros(1)
        area, s, slope = len(i) * CELL ** 2, R5[0][I], np.hypot(R5[1][I], R5[2][I])
        box = min(np.prod(np.ptp(i @ np.array([[c, -t], [t, c]]) * CELL, axis=0) + CELL) for c, t in turns)
        pb, h = G["build"][I], G["height"][I]
        g, br, gs, bs = (v[I] for v in G["colour"])
        F.append([area, area / box, q.solidity, q.perimeter * CELL / np.sqrt(area),
                  pb.mean(), np.percentile(pb, 10), G["plant"][I].mean(), (pb > .6).mean(), G["build"][b][rim].mean(),
                  np.median(h), np.percentile(h, 10), np.percentile(h, 90),
                  np.median(d), np.percentile(d, 10), (d > 1.5).mean(),
                  np.median(R3[0][I]), np.median(s), np.median(R9[0][I]), np.percentile(s, 75),
                  *_faces(z, ok, s, [v[I] for v in R5[1:]], i, rng),
                  g.mean(), g.std(), br.mean(), br.std(), gs.mean(), bs.mean(), 1 - ok.mean(),
                  np.median(slope), slope.std(), G["upright"][I].mean(), G["plant"][b][ring].mean() if ring.any() else 0,
                  np.nan if mapped is None else mapped[I].mean()])
        ids.append(q.label)
    return np.array(F, np.float32).reshape(-1, len(NAMES)), np.array(ids, int)


def fit_map(outline, build, reach=8):
    """Outlines are often a metre or two off. Moves them (up to 4 m) to where the building model sees buildings.

    Returns the moved outlines, a little widened, and the move in metres."""
    H, W = outline.shape
    e, best = build - .3, (-np.inf, 0, 0)
    for a in range(-reach, reach + 1):
        for b in range(-reach, reach + 1):
            m = outline[max(0, -a):H - max(0, a), max(0, -b):W - max(0, b)]
            v = e[max(0, a):H + min(0, a), max(0, b):W + min(0, b)][m].sum() - .5 * (abs(a) + abs(b))
            if v > best[0]:
                best = (v, a, b)
    _, a, b = best
    out = np.zeros_like(outline)
    out[max(0, a):H + min(0, a), max(0, b):W + min(0, b)] = outline[max(0, -a):H - max(0, a), max(0, -b):W - max(0, b)]
    return nd.binary_dilation(out, iterations=2), (a * CELL, b * CELL)


def outline_raster(ctx, C):
    """The map step's outlines on this step's grid, None without a map. C: cell centres from the file's lowest corner."""
    ids = ctx.rasters.get("map_id")
    if ids is None:
        return None
    lo, g = C[:, :2].min(0) + ctx.xyz[:, :2].min(0), ctx.grid
    shp = np.floor((C[:, :2] - C[:, :2].min(0)) / CELL).astype(int).max(0) + 1
    col = np.floor((lo[0] + (np.arange(shp[0]) + .5) * CELL - g.x0) / g.res).astype(int).clip(0, g.nx - 1)
    row = np.floor((lo[1] + (np.arange(shp[1]) + .5) * CELL - g.y0) / g.res).astype(int).clip(0, g.ny - 1)
    return (ids[np.ix_(row, col)] > 0).T


def load():
    import lightgbm as lgb
    return [lgb.Booster(model_str=s) for s in gzip.decompress(MODEL.read_bytes()).decode().split(JOIN)]


def answers(G, L, mapped, models, rng):
    """How sure the judge is that each object of the label image is a building."""
    F, ids = measure(G, L, mapped, rng)
    return ids, np.mean([m.predict(F) for m in models], 0) if len(ids) else np.zeros(0)


def judge(C, p, E, outline, models, yes):
    """Per cell: does it belong to an object the judge calls a building? Then a small report, and what the check page needs."""
    G = rasters(C, p, E)
    rep, mapped = {}, None
    if outline is not None:
        mapped, move = fit_map(outline, G["build"])
        rep["map_moved_m"] = [float(v) for v in move]
    score, rng = np.zeros(G["z"].shape), np.random.default_rng(0)
    for cut in CUTS:
        L, n = objects(G, cut)
        ids, sure = answers(G, L, mapped, models, rng)
        if len(ids):
            v = np.zeros(n + 1)
            v[ids] = sure
            score += v[L] / len(CUTS)
        if cut == CUTS[0]:
            rep["objects"], loose = len(ids), (L, ids, sure)
    good = score > yes
    rep["buildings"] = int(nd.label(good)[1])
    good = nd.binary_dilation(good)
    ij = G["ij"]
    return good[ij[:, 0], ij[:, 1]] & (p[:, 2] > CUTS[0]), rep, {"G": G, "loose": loose, "mapped": mapped, "models": models}
