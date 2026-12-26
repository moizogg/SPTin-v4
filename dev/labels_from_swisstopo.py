"""True classes for a Swiss drone cloud, copied from the official laser scan. No hand labels.

    python dev/labels_from_swisstopo.py cloud.laz --out cloud_labelled.laz [--box x0 y0 x1 y1]

The cloud must be in Swiss coordinates (LV95, EPSG 2056). swissSURFACE3D squares (1 km, 150 to 350 MB each) of the two
newest flights are fetched from data.geo.admin.ch, lined up with the cloud and compared point by point. A point
gets a class only where the scan around it is of one kind and both flights agree, so new houses and felled trees teach
nothing. Codes: 2 ground, 5 plants (0.5 m and higher), 6 building, 31 not known. Free data, commercial use allowed;
the source must be named: "Source: Federal Office of Topography swisstopo".
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
import zipfile

import laspy
import numpy as np
from scipy.spatial import cKDTree

STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d/items?limit=50&bbox="
UNKNOWN = 31


def lonlat(e, n):
    """LV95 to WGS84, swisstopo's approximate formula (1 m)."""
    y, x = (e - 2600000) / 1e6, (n - 1200000) / 1e6
    lon = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y ** 3
    lat = 16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x - 0.0447 * y * y * x - 0.0140 * x ** 3
    return lon * 100 / 36, lat * 100 / 36


def squares(lo, hi):
    """Per km square the links of the two newest flights, newest first."""
    out = []
    for e in range(int(lo[0] // 1000), int(hi[0] // 1000) + 1):
        for n in range(int(lo[1] // 1000), int(hi[1] // 1000) + 1):
            lon, lat = lonlat(e * 1000 + 500, n * 1000 + 500)
            with urllib.request.urlopen(f"{STAC}{lon - .001},{lat - .001},{lon + .001},{lat + .001}", timeout=60) as r:
                items = [f for f in json.load(r)["features"] if f["id"].endswith(f"_{e}-{n}")]
            items.sort(key=lambda f: f["properties"]["datetime"], reverse=True)
            out.append([next(iter(f["assets"].values()))["href"] for f in items[:2]])
    return out


def fetch(url, lo, hi, tmp):
    f = os.path.join(tmp, os.path.basename(url))
    print("fetching", os.path.basename(url), flush=True)
    urllib.request.urlretrieve(url, f)
    if f.endswith(".zip"):
        with zipfile.ZipFile(f) as z:
            name = next(n for n in z.namelist() if n.lower().endswith((".las", ".laz")))
            z.extract(name, tmp)
        os.remove(f)
        f = os.path.join(tmp, name)
    P = []
    with laspy.open(f) as r:
        for p in r.chunk_iterator(4_000_000):
            x, y = np.asarray(p.x), np.asarray(p.y)
            m = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
            P.append(np.c_[x[m], y[m], np.asarray(p.z)[m], np.asarray(p.classification)[m]])
    os.remove(f)
    return np.concatenate(P)


def line_up(scan, tree, cloud):
    """Small shift that puts ground and roofs of the scan onto the cloud."""
    s = scan[np.isin(scan[:, 3], (2, 6)), :3]
    s = s[np.random.default_rng(0).permutation(len(s))[:300000]]
    xy = cKDTree(cloud[::20, :2])
    d, i = xy.query(s[:, :2], distance_upper_bound=.5)
    move = np.array([0, 0, np.median(cloud[::20][i[d < .5], 2] - s[d < .5, 2])])
    for _ in range(15):
        d, i = tree.query(s + move, workers=-1)
        m = d < max(.35, np.median(d))
        move = move + np.median(cloud[i[m]] - (s[m] + move), 0)
    return move, float((d < .3).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cloud")
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", nargs=4, type=float)
    a = ap.parse_args()
    las = laspy.read(a.cloud)
    if a.box:
        x, y = np.asarray(las.x), np.asarray(las.y)
        las.points = las.points[(x >= a.box[0]) & (x < a.box[2]) & (y >= a.box[1]) & (y < a.box[3])]
    c = np.asarray(las.xyz)
    lo, hi = c.min(0) - 5, c.max(0) + 5
    if not (2480000 < lo[0] < 2840000 and 1070000 < lo[1] < 1300000):
        raise SystemExit("the cloud is not in Swiss coordinates (LV95)")
    flights = [[], []]
    with tempfile.TemporaryDirectory() as tmp:
        for links in squares(lo, hi):
            for nr, url in enumerate(links):
                flights[nr].append(fetch(url, lo, hi, tmp))
    tree, kind = cKDTree(c), np.full(256, 9, np.uint8)
    kind[2], kind[3], kind[6] = 0, 1, 2
    seen = []
    for nr, (parts, k, reach) in enumerate(zip(flights, (3, 2), (.7, 1.0))):
        s = np.concatenate(parts) if parts else np.zeros((0, 4))
        if len(s) < 1000:
            if nr == 0:
                raise SystemExit("no official scan here")
            seen.append(np.full(len(c), 8, np.uint8))
            continue
        move, fit = line_up(s, tree, c)
        print(f"flight {nr + 1}: {len(s):,} points, shift {move.round(2)} m, {fit:.0%} of ground and roofs within 0.3 m", flush=True)
        if nr == 0:
            g = s[s[:, 3] == 2, :3] + move
            h = c[:, 2] - g[cKDTree(g[:, :2]).query(c[:, :2], workers=-1)[1], 2]
        i = cKDTree(s[:, :3] + move).query(c, k=k, distance_upper_bound=reach, workers=-1)[1]
        near = np.r_[kind[s[:, 3].astype(int)], 8][i].astype(np.uint8)          # 8: nothing near
        seen.append(np.where(((near == near[:, :1]) | (near == 8)).all(1), near[:, 0], 9))
    new, old = seen
    lab = np.where((new < 3) & ((old == new) | (old == 8)), new, 9)
    lab[(lab == 1) & (h < .5)] = 9
    las.classification = np.array([2, 5, 6] + [UNKNOWN] * 7, np.uint8)[lab]
    las.write(a.out)
    print(f"{(lab < 3).mean():.0%} of {len(c):,} points labelled: ground {(lab == 0).sum():,}, plants {(lab == 1).sum():,}, building {(lab == 2).sum():,}")


if __name__ == "__main__":
    main()
