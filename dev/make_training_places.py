"""Drone-like clouds with true classes for dev/train_object_judge.py, made from official Swiss data.

    python dev/make_training_places.py places              # 24 places, two pieces of 200 m each, about 6 minutes, 1.5 GB
    python dev/make_training_places.py places zug basel    # only these

Points and classes come from the laser scan swissSURFACE3D, colours from the aerial photo SWISSIMAGE 10 cm. A laser scan
looks different from a drone photo cloud, so the points are rebuilt: only the skin that a camera sees, much denser, house
walls below the roof edges, trees melted to smooth domes (some brown or grey), soft edges and noise, each differently strong.
Source: Federal Office of Topography swisstopo. Free data, commercial use allowed when the source is named.
Needs rasterio (pip install rasterio). More places: add a line to PLACES (longitude, latitude).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

PLACES = {
    "geneva_old": (6.148, 46.201), "geneva_villas": (6.10, 46.19), "lausanne": (6.64, 46.52), "zermatt": (7.748, 46.021),
    "lugano": (8.955, 46.005), "locarno": (8.79, 46.175), "bern": (7.451, 46.948), "gallen_ind": (9.33, 47.41),
    "langnau": (7.785, 46.939), "davos": (9.83, 46.80), "basel": (7.60, 47.55), "muttenz": (7.65, 47.53),
    "romont": (7.02, 46.70), "thun": (7.63, 46.75), "sion": (7.36, 46.22), "winterthur": (8.72, 47.50),
    "appenzell": (9.41, 47.33), "chur": (9.53, 46.85), "soglio": (9.54, 46.342), "interlaken": (7.86, 46.685),
    "neuchatel": (6.93, 46.99), "chaux": (6.825, 47.10), "zug": (8.515, 47.175), "rorschach": (9.49, 47.477)}
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/{}/items?limit=50&bbox={},{},{},{}"
SIZE, STEP = 200.0, 10          # m, side of a piece, search step for pieces with buildings, plants and ground


def links(collection, e, n, lon, lat):
    """Files of the newest survey of one official 1 km tile."""
    items = json.load(urllib.request.urlopen(STAC.format(collection, lon, lat, lon + 1e-4, lat + 1e-4), timeout=60))["features"]
    items = sorted((i for i in items if i["id"].endswith(f"_{e}-{n}")), key=lambda i: i["properties"]["datetime"])
    return [a["href"] for a in items[-1]["assets"].values()]


def scan(url):
    """x y z class of a scan tile."""
    import laspy
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "scan" + (".zip" if url.endswith(".zip") else ".laz"))
        urllib.request.urlretrieve(url, f)
        if f.endswith(".zip"):
            z = zipfile.ZipFile(f)
            name = next(q for q in z.namelist() if q.lower().endswith((".las", ".laz")))
            f = z.extract(name, tmp)
        with laspy.open(f) as r:
            return np.concatenate([np.c_[np.asarray(p.x), np.asarray(p.y), np.asarray(p.z), np.asarray(p.classification)]
                                   for p in r.chunk_iterator(4_000_000)])


def fill(a):
    return a[tuple(nd.distance_transform_edt(~np.isfinite(a), return_distances=False, return_indices=True))]


def skin(a, rng, per_m2):
    """What a camera sees of the scan, dense, with house walls. Returns points, classes and which points are walls."""
    lo, c = a[:, :2].min(0), .5
    ij = np.floor((a[:, :2] - lo) / c).astype(int)
    I, shp, k = (ij[:, 0], ij[:, 1]), tuple(ij.max(0) + 1), a[:, 3]
    top = np.full(shp, -np.inf)
    np.maximum.at(top, I, a[:, 2])
    top = fill(top)
    below = top[I] - a[:, 2]
    s = a[(below < .4) | ((k == 3) & ((below < 1.) | (a[:, 2] > nd.minimum_filter(top, 5)[I] + .3)))]
    # new points on the small triangles between neighbours
    flat, n = np.array([1, 1, .7]), int(per_m2 * np.prod(np.ptp(s[:, :2], axis=0)))
    b = rng.integers(0, len(s), n)
    nb = cKDTree(s[:, :3] * flat).query(s[b, :3] * flat, k=7)[1]
    j, l = nb[np.arange(n), rng.integers(1, 7, n)], nb[np.arange(n), rng.integers(1, 7, n)]
    w = rng.dirichlet([1, 1, 1], n)
    x = w[:, :1] * s[b, :3] + w[:, 1:2] * s[j, :3] + w[:, 2:] * s[l, :3]
    kk = np.where((s[b, 3] == s[j, 3]) & (s[b, 3] == s[l, 3]), s[b, 3], 1)
    ok = np.abs(s[j, 2] - s[b, 2]) + np.abs(s[l, 2] - s[b, 2]) < np.where(kk == 3, 4., 1.5)
    x, kk, wall = x[ok], kk[ok], np.zeros(int(ok.sum()), bool)
    # walls: from the roof edge to the ground, most sides seen, some not
    house, ground, g = np.zeros(shp, bool), np.full(shp, np.inf), k == 2
    house[ij[k == 6, 0], ij[k == 6, 1]] = True
    house = nd.binary_closing(house)
    np.minimum.at(ground, (ij[g, 0], ij[g, 1]), a[g, 2])
    ground = fill(ground)
    seen = nd.gaussian_filter(rng.normal(size=shp), 8)
    y = np.argwhere(house & ~nd.binary_erosion(house) & (seen > np.quantile(seen, .3)) & (top - ground > 2))
    if len(y):
        h = (top - ground)[y[:, 0], y[:, 1]]
        e = np.repeat(np.arange(len(y)), np.maximum((h * c * per_m2 * rng.uniform(.3, .9)).astype(int), 1))
        v = np.c_[lo + (y[e] + rng.uniform(0, 1, (len(e), 2))) * c + rng.normal(0, .04, (len(e), 2)),
                  ground[y[e, 0], y[e, 1]] + rng.uniform(0, 1, len(e)) * h[e]]
        x, kk, wall = np.r_[x, v], np.r_[kk, np.full(len(v), 6)], np.r_[wall, np.ones(len(v), bool)]
    q = np.floor((x[:, :2] - lo) / c).astype(int).clip(0, np.array(shp) - 1)
    hag = x[:, 2] - ground[q[:, 0], q[:, 1]]
    kk = np.where(kk == 3, np.where(hag < .5, 1, 5), np.where(np.isin(kk, (2, 6)), kk, 1))
    return x, kk.astype(np.uint8), wall


def pull(x, i, radius, k, cell):
    """Points i of x moved to the middle of their neighbours: the smoothing a photo cloud has."""
    v = np.floor((x - x.min(0)) / cell).astype(np.int64)
    base = x[np.unique(v @ np.array([1 << 40, 1 << 20, 1]), return_index=True)[1]]
    t, out = cKDTree(base), np.empty((len(i), 3))
    for a in range(0, len(i), 200000):
        d, j = t.query(x[i[a:a + 200000]], k=min(k, len(base)))
        w = np.exp(-(d / radius) ** 2)[:, :, None]
        out[a:a + 200000] = (base[j] * w).sum(1) / w.sum(1)
    return out


def like_a_drone(x, k, rgb, rng):
    """Trees melted to domes, soft houses, noise."""
    x, c, keep = x - x.min(0), rgb.astype(np.float32), np.ones(len(x), bool)
    p = np.flatnonzero(k == 5)
    if len(p) > 500:
        y, area = x[p], np.floor(x[p, :2] / 12).astype(int)
        shp = tuple(area.max(0) + 1)
        A = (area[:, 0], area[:, 1])
        radius, tint = rng.choice([0, .7, 1.1, 1.6], size=shp, p=[.2, .25, .3, .25])[A], rng.random(shp)[A]
        g = np.floor(y[:, :2] / .5).astype(int)
        top = np.full(tuple(g.max(0) + 1), -np.inf)
        np.maximum.at(top, (g[:, 0], g[:, 1]), y[:, 2])
        dome = nd.gaussian_filter(nd.median_filter(fill(top), 3), rng.uniform(1, 3))[g[:, 0], g[:, 1]]
        out = y.copy()
        for r, n in ((.7, 14), (1.1, 30), (1.6, 55)):
            m = np.flatnonzero(radius == r)
            if len(m):
                out[m] = pull(y, m, r, n, .3)
                h = m[y[m, 2] > dome[m] - 1.2]
                out[h, 2] = .2 * out[h, 2] + .8 * dome[h]
                out[m] += rng.normal(0, .02, (len(m), 3))
        x[p] = out
        e, mix = p[tint < .2], rng.uniform(.5, 1.1)                      # brown: red and green change places
        c[e, 0], c[e, 1] = c[e, 0] * (1 - mix) + c[e, 1] * mix * 1.1, c[e, 1] * (1 - mix) + c[e, 0] * mix * .9
        e = p[(tint >= .2) & (tint < .3)]
        c[e] = c[e] * .35 + c[e].mean(1, keepdims=True) * .65            # grey
        keep[p[(radius > 0) & (rng.random(len(p)) < .3)]] = False
    b, r = np.flatnonzero(k == 6), rng.choice([0, .35, .6, .9])
    if r and len(b) > 500:
        x[b] = pull(x[b], np.arange(len(b)), r, {.35: 8, .6: 18, .9: 36}[r], .2)
    x += rng.normal(0, rng.choice([0, .03, .08, .15], p=[.35, .3, .2, .15]), x.shape) * [.5, .5, 1]
    keep &= rng.random(len(x)) < rng.uniform(.4, 1)
    return x[keep], k[keep], c[keep].clip(0, 255)


def make(name, out):
    import laspy
    import rasterio
    from pyproj import CRS, Transformer
    from rasterio.windows import from_bounds
    t0, (lon, lat) = time.time(), PLACES[name]
    if os.path.exists(os.path.join(out, f"{name}_1.laz")):
        return f"{name}: already there"
    x, y = Transformer.from_crs(4326, 2056, always_xy=True).transform(lon, lat)
    e, n, rng = int(x // 1000), int(y // 1000), np.random.default_rng(zlib.crc32(name.encode()))
    a = scan(links("ch.swisstopo.swisssurface3d", e, n, lon, lat)[0])
    photo = next(u for u in links("ch.swisstopo.swissimage-dop10", e, n, lon, lat) if "_0.1_" in u)
    # the two windows with the best mixture
    corner, w = np.array([e, n]) * 1000., int(SIZE / STEP)
    ij = np.floor((a[:, :2] - corner) / STEP).astype(int).clip(0, 1000 // STEP - 1) @ np.array([1000 // STEP, 1])

    def share(c):
        m = np.bincount(ij[a[:, 3] == c], minlength=(1000 // STEP) ** 2).reshape(1000 // STEP, -1).astype(float)
        return nd.uniform_filter(m, w, mode="constant")[w // 2:-w // 2 + 1, w // 2:-w // 2 + 1]

    m = np.stack([share(c) for c in (2, 3, 6)])
    good = np.minimum(m / (m.sum(0) + 1e-9), .25).sum(0)
    for nr in range(2):
        i = np.array(np.unravel_index((good + rng.uniform(0, .05, good.shape)).argmax(), good.shape))
        good[max(0, i[0] - w):i[0] + w, max(0, i[1] - w):i[1] + w] = -1
        lo = corner + i * STEP
        xyz, k, wall = skin(a[((a[:, :2] >= lo) & (a[:, :2] < lo + SIZE)).all(1)], rng, rng.choice([40, 70, 110]))
        with rasterio.open("/vsicurl/" + photo) as r:
            im = r.read((1, 2, 3), window=from_bounds(*lo, *(lo + SIZE), r.transform), boundless=True).astype(np.float32)
        im, at = nd.gaussian_filter(im, (0, .7, .7)), xyz[:, :2] + np.where(wall[:, None], rng.normal(0, .35, (len(xyz), 2)), 0)
        row = ((lo[1] + SIZE - at[:, 1]) / SIZE * im.shape[1]).astype(int).clip(0, im.shape[1] - 1)
        rgb = im[:, row, ((at[:, 0] - lo[0]) / SIZE * im.shape[2]).astype(int).clip(0, im.shape[2] - 1)].T
        rgb[wall] = (rgb[wall] * .5 + rgb[wall].mean(1, keepdims=True) * .5) * rng.uniform(.6, 1.1)
        rgb = np.clip(rgb * rng.uniform(.85, 1.15, 3) + rng.normal(0, 4, rgb.shape), 0, 255)
        low = xyz.min(0)
        xyz, k, rgb = like_a_drone(xyz, k, rgb, rng)
        las = laspy.LasData(laspy.LasHeader(point_format=7, version="1.4"))
        las.header.scales, las.header.offsets = [.001] * 3, np.floor(low)
        las.header.add_crs(CRS.from_epsg(2056))
        las.x, las.y, las.z = (xyz + low).T
        las.red, las.green, las.blue = (rgb.astype(np.uint16) * 257).T
        las.classification = k
        las.write(os.path.join(out, f"{name}_{nr}.laz"))
    return f"{name}: two pieces, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    os.makedirs(sys.argv[1], exist_ok=True)
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        for f in [ex.submit(make, q, sys.argv[1]) for q in sys.argv[2:] or PLACES]:
            print(f.result(), flush=True)
