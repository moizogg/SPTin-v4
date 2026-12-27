"""Train the judge of whole objects (sptin_v4/building/object_judge.py) again, for example with more places.

1. Places to learn from, drone-like clouds made from official Swiss scans and photos (dev/make_training_places.py):
       python dev/make_training_places.py places
2. Labelled drone clouds (las/laz with colour and true classes) can be added. The shares must come from a building model
   that never learned that place, or the judge learns to trust it too much:
       python dev/train_building_model.py ODMSemantic3D/datasets --out no_kadluby.txt.gz --leave-out kadluby
3.     python dev/train_object_judge.py --generated places/*.laz --real kadluby=kadluby_0_1.laz,no_kadluby.txt.gz,32634 \\
              --work cells --out sptin_v4/models/object_judge.txt.gz
   The last part is the EPSG code, for clouds without a coordinate system; it is needed for the building map.
   --leave-out kadluby gives a judge for a fair test on that place.

The first run needs about 15 seconds per place, the results are kept in --work and used again.
"""
from __future__ import annotations

import argparse
import gzip
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sptin_v4.building import object_judge as oj  # noqa: E402

P = dict(objective="binary", num_leaves=7, learning_rate=.05, min_data_in_leaf=15, lambda_l2=5, feature_fraction=.6,
         bagging_fraction=.8, bagging_freq=1, num_threads=2, verbose=-1)
ROUNDS, MODELS = 150, 3
REAL_WEIGHT = 3.0        # a labelled drone cloud counts more than a generated one
MAP_GAPS = 0.6           # so many buildings lose their outline while learning: maps are not complete everywhere
NO_COLOUR = 0.3          # so many objects lose their colour while learning
CODE = np.full(256, 3, np.uint8)
CODE[[2, 11]], CODE[[3, 4, 5]], CODE[6] = 0, 1, 2


def prepare(path, model, epsg, out):
    """Cells, shares and map outlines of one cloud, saved in out."""
    import laspy
    import lightgbm as lgb
    from pyproj import CRS, Transformer
    from sptin_v4.building import building_model as bm
    from sptin_v4.grid import Grid
    from sptin_v4.voters import map_voter as mv
    las = laspy.read(path)
    xyz, code = np.asarray(las.xyz), CODE[np.asarray(las.classification)]
    booster = lgb.Booster(model_str=gzip.decompress(Path(model).read_bytes()).decode())
    inv, C, p, E = bm.cell_share(xyz, np.c_[las.red, las.green, las.blue], booster, oj.EXTRA, log=lambda *a: None)
    truth = np.column_stack([np.bincount(inv, weights=code == c, minlength=len(C)) for c in range(4)]).argmax(1)
    crs, outline = CRS.from_epsg(epsg) if epsg else las.header.parse_crs(), np.zeros(0)
    if crs is not None:
        lo = xyz[:, :2].min(0) + C[:, :2].min(0)
        shp = np.floor((C[:, :2] - C[:, :2].min(0)) / oj.CELL).astype(int).max(0) + 1
        hi = lo + shp * oj.CELL
        f, how = mv.fetch_outlines(*mv.lonlat_box(crs, *(lo - 50), *(hi + 50)))
        polys = mv._read_polygons_lonlat(f) if f else []
        if len(polys) >= 3:
            to = Transformer.from_crs(4326, mv._horizontal_crs(crs), always_xy=True)
            polys = [(np.column_stack(to.transform(*a.T)), [np.column_stack(to.transform(*h.T)) for h in hs]) for a, hs in polys]
            outline = mv.rasterize_polygons(polys, Grid(lo[0], lo[1], oj.CELL, int(shp[0]), int(shp[1]))).T > 0
        elif not f:
            print(f"{path}: no building map, {how}", flush=True)
    np.savez(out, C=C, p=p, t=truth, E=E, outline=outline)


def table(f):
    """Every object of one prepared cloud: its numbers, the share that is really building and the share not known."""
    d, rng = np.load(f), np.random.default_rng(0)
    G, F, y, u = oj.rasters(d["C"], d["p"], d["E"]), [], [], []
    mapped = oj.fit_map(d["outline"], G["build"])[0] if d["outline"].size else None
    ij, C = G["ij"], d["C"]
    top = C[:, 2] > G["z"][ij[:, 0], ij[:, 1]] - .4
    q, n = np.ravel_multi_index(ij[top].T, G["z"].shape), G["z"].size
    seen, build, other = (np.bincount(q, weights=w[top], minlength=n) for w in (np.ones(len(C)), d["t"] == 2, d["t"] == 3))
    for cut in oj.CUTS:
        L, _ = oj.objects(G, cut)
        f_, ids = oj.measure(G, L, mapped, rng)
        c = [np.bincount(L.ravel(), weights=w, minlength=L.max() + 1)[ids] for w in (seen, build, other)]
        F.append(f_)
        y.append(c[1] / np.maximum(c[0], 1))
        u.append(c[2] / np.maximum(c[0], 1))
    return np.concatenate(F), np.concatenate(y), np.concatenate(u)


def learn(tables, real, seed):
    """tables: list of (F, y, u), real: True for labelled drone clouds."""
    import lightgbm as lgb
    rng, X, Y, W, m = np.random.default_rng(seed), [], [], [], oj.NAMES.index("map")
    for (F, y, u), r in zip(tables, real):
        ok = (u < .5) & ((y < .3) | (y > .6))
        F, y = F[ok], y[ok] > .5
        for way in ("no map", "map", "map with gaps"):
            G = F.copy()
            if way == "no map":
                G[:, m] = np.nan
            elif way == "map with gaps":
                G[y & (rng.random(len(G)) < MAP_GAPS) & np.isfinite(G[:, m]), m] = 0
            X.append(G)
            Y.append(y)
            W.append(np.where(F[:, 0] < 12, .5, 1.) * (REAL_WEIGHT if r else 1.))
    X, Y, W = np.concatenate(X), np.concatenate(Y), np.concatenate(W)
    colour = [i for i, n in enumerate(oj.NAMES) if n.startswith(("green", "bright"))]
    X[np.ix_(rng.random(len(X)) < NO_COLOUR, colour)] = np.nan
    return lgb.train({**P, "seed": seed}, lgb.Dataset(X, Y, weight=W, feature_name=oj.NAMES), ROUNDS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", nargs="*", default=[])
    ap.add_argument("--real", action="append", default=[], metavar="PLACE=FILE,MODEL[,EPSG]")
    ap.add_argument("--work", default="object_judge_cells", help="prepared clouds, also ones that are there already")
    ap.add_argument("--leave-out", default="", help="places that are not learned, with commas between them")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0, work = time.time(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    todo = [(f, ROOT / "sptin_v4/models/building_model.txt.gz", 0, work / f"generated__{Path(f).stem}.npz") for f in a.generated]
    for r in a.real:
        place, rest = r.split("=", 1)
        f, model, epsg = (rest.split(",") + ["0"])[:3]
        todo.append((f, model, int(epsg), work / f"real_{place}__{Path(f).stem}.npz"))
    with ProcessPoolExecutor(a.jobs) as ex:
        for j in [ex.submit(prepare, *t) for t in todo if not t[3].exists()]:
            j.result()
            print(f"   prepared, {time.time() - t0:.0f} s", flush=True)
        out = {f"real_{p}__" for p in a.leave_out.split(",") if p}
        use = [f for f in sorted(work.glob("*__*.npz")) if not any(f.name.startswith(p) for p in out)]
        tables = list(ex.map(table, use))
    print(f"{len(use)} clouds, {sum(len(t[1]) for t in tables):,} objects, {time.time() - t0:.0f} s", flush=True)
    models = [learn(tables, [f.name.startswith("real_") for f in use], s) for s in range(MODELS)]
    Path(a.out).write_bytes(gzip.compress(oj.JOIN.join(m.model_to_string() for m in models).encode(), 9, mtime=0))
    print(f"saved {a.out}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
