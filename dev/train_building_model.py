"""Train the building model (sptin_v4/building/building_model.py) again, for example with more labelled clouds.

    git clone --depth 1 https://github.com/OpenDroneMap/ODMSemantic3D
    python dev/train_building_model.py ODMSemantic3D/datasets --out sptin_v4/models/building_model.txt.gz
    python dev/train_building_model.py ODMSemantic3D/datasets --out test.txt.gz --leave-out kadluby     # fair test: this place is not learned

Clouds labelled by dev/labels_from_swisstopo.py are added with --more <place>=<file.laz>, as often as needed.

To add a cloud: a las/laz with colour and true classes (2 and 11 ground, 3 4 5 plants, 6 building, 31 not known,
the rest other),
one more line in PLACES. Clouds of the same place share a name. Each cloud is learned twice, as it is and thinned to
20 points per m2, so that sparse files work too. A line per cloud; about 6 minutes and 8 GB of memory.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sptin_v4.building.building_model import VOX, cells, even_colour, features, mean  # noqa: E402

# file, place, piece to use (metres from the lower left corner; big clouds are cut to the part with buildings)
PLACES = [("walter", "walter", None), ("odm_data_toledo", "toledo", None), ("drone_dataset_jwcate-roads", "jwcate", None),
          ("drone_dataset_sheffield_park_1", "sheffield", None), ("odm_data_aukerman-roads", "aukerman", None),
          ("kadluby_0_1", "kadluby", None), ("odm_data_waterbury-roads_1", "waterbury", (0, 0, 270, 620)),
          ("odm_data_waterbury-roads_2", "waterbury", (0, 350, 300, 800)), ("odm_wietrznia-sampled-0_7", "wietrznia", (0, 50, 480, 300))]
PER_CLASS = 25000        # cells per class and place, once as it is and once thinned
WEIGHT = (1.2, 1.0, 1.0, 0.4)     # ground, plant, building, other
P = dict(objective="multiclass", num_class=4, num_leaves=63, learning_rate=.12, min_data_in_leaf=300, feature_fraction=.5,
         bagging_fraction=.6, bagging_freq=1, lambda_l2=10, verbose=-1, seed=0)
CODE = np.full(256, 3, np.uint8)
CODE[[2, 11]], CODE[[3, 4, 5]], CODE[6], CODE[31] = 0, 1, 2, 9


def take(xyz, rgb, code, per_class, rng):
    """Cells of one cloud whose points agree on the class, the same number per class."""
    inv, cnt = cells(xyz, VOX)
    C = np.column_stack([mean(inv, cnt, xyz[:, j]) for j in range(3)])
    X, names, _ = features(C, np.column_stack([mean(inv, cnt, rgb[:, j]) for j in range(3)]))
    V = np.column_stack([mean(inv, cnt, code == q) for q in range(4)])
    y, pure = V.argmax(1), V.max(1) > .9
    i = np.concatenate([rng.permutation(np.flatnonzero((y == c) & pure))[:per_class] for c in range(4)])
    return X[i], y[i], names


def cloud_cells(path, box, n, rng):
    """What one labelled cloud teaches: (features, classes) as it is and, if it is dense, thinned. Also names and density."""
    import laspy
    las = laspy.read(path)
    x, k = np.asarray(las.xyz), CODE[np.asarray(las.classification)]
    x, col = x - x.min(0), even_colour(np.c_[las.red, las.green, las.blue])
    del las
    if box:
        m = (x[:, 0] >= box[0]) & (x[:, 0] < box[2]) & (x[:, 1] >= box[1]) & (x[:, 1] < box[3])
        x, col, k = x[m], col[m], k[m]
    per_m2 = len(x) / len(np.unique(np.floor(x[:, :2]).astype(np.int64) @ np.array([1 << 20, 1])))
    out = []
    for thin in (False, True):
        m = rng.random(len(x)) < 20 / per_m2 if thin else np.ones(len(x), bool)
        if thin and per_m2 < 35:
            continue
        X, y, names = take(x[m], col[m], k[m], n, rng)
        out.append((X, y))
    return out, names, per_m2


def fit(S, names, places, rng):
    """S: list of (features, classes, number of the place), places: how many places there are. Returns model and cells."""
    import lightgbm as lgb
    X, y, g = (np.concatenate(v) for v in zip(*((X, y, np.full(len(y), p)) for X, y, p in S)))
    # other light, and a quarter without colour so that shape is learned on its own
    bright = [j for j, n in enumerate(names) if n.startswith("bright") and "sd" not in n]
    X[:, bright] *= rng.uniform(.6, 1.4, (len(X), 1))
    colour = [j for j, n in enumerate(names) if n.split("_")[0] in ("green", "red", "blue", "bright")]
    X[np.ix_(rng.random(len(X)) < .25, colour)] = np.nan
    w = np.zeros(len(y))
    for c in range(4):                      # every place and every class counts the same
        q = y == c
        w[q] = np.minimum(1 / np.bincount(g[q], minlength=places)[g[q]], 1 / 8000)
        w[q] *= WEIGHT[c] / w[q].sum()
    return lgb.train(P, lgb.Dataset(X, y, weight=w * len(y) / w.sum(), feature_name=names), 130), len(y)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leave-out", help="name of a place that is not learned")
    ap.add_argument("--more", action="append", default=[], metavar="PLACE=FILE")
    a = ap.parse_args()
    rng, S, t0 = np.random.default_rng(0), [], time.time()
    every = PLACES + [(Path(f).resolve(), p, None) for p, f in (m.split("=", 1) for m in a.more)]
    use = [p for p in every if p[1] != a.leave_out]
    number = {p: i for i, p in enumerate(dict.fromkeys(p[1] for p in every))}
    for nr, (name, place, box) in enumerate(use):
        path = name if isinstance(name, Path) else Path(a.folder) / f"{name}.laz"
        got, names, per_m2 = cloud_cells(path, box, PER_CLASS // sum(p[1] == place for p in use), rng)
        S += [(X, y, number[place]) for X, y in got]
        print(f"{nr + 1} of {len(use)}: {getattr(name, 'stem', name)}, {per_m2:.0f} points per m2, {time.time() - t0:.0f} s", flush=True)
    m, n = fit(S, names, len(every), rng)
    Path(a.out).write_bytes(gzip.compress(m.model_to_string().encode(), 9, mtime=0))
    print(f"{n:,} cells learned, saved {a.out}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
