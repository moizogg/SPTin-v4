"""The fixed score: how well does the classifier find buildings in places its models have never seen?

    git clone --depth 1 https://github.com/OpenDroneMap/ODMSemantic3D
    python dev/make_training_places.py places
    python dev/score_unseen.py ODMSemantic3D/datasets --generated places --work score                 # score this version
    python dev/score_unseen.py ODMSemantic3D/datasets --generated places --work score --keep "4.6.0"  # ... and keep it as the
                                                                                                      # result to beat
Every piece of cloud in PIECES is classified from start to end by the code as it is now, without SPT. The two trained models are
trained again for every place, without that place. The classes are taken out of the file before the run and are only used to
count. What is counted is read from the written file, building by building:

  missed     a true building of 12 m2 or more, less than half of it is building in the result
  complete   90 % or more of it
  holes      patches of 4 m2 or more that are missing in a building that was found (strips under 1.5 m do not count)
  false      patches of 12 m2 or more that are building only in the result, alone or joined to a true building
             (same rule for strips). Patches the true classes leave open (cars, stands without a class) are listed, not counted
  overlap    points that are building in both / points that are building in either, average of the pieces

The result is compared with dev/score_to_beat.json and every building that changed is named. The first run trains the models
(about 50 minutes with 4 cores), they are kept in --work until the model code or the training changes. Later runs only
classify (about 25 minutes). Pictures: <work>/pictures. A labelled cloud of your own can be scored too, nothing learns from it:
--own name=file.laz. Its result stays in --work and never goes into dev/score_to_beat.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TO_BEAT = ROOT / "dev/score_to_beat.json"

# piece: cloud, place, box (metres from the lower left corner of the cloud)
PIECES = {
    "kadluby_west": ("kadluby_0_1", "kadluby", (0, 50, 250, 300)), "kadluby_east": ("kadluby_0_1", "kadluby", (250, 0, 456, 300)),
    "waterbury_west": ("odm_data_waterbury-roads_2", "waterbury", (20, 340, 285, 600)),
    "waterbury_east": ("odm_data_waterbury-roads_2", "waterbury", (285, 520, 600, 803)),
    "waterbury_south": ("odm_data_waterbury-roads_1", "waterbury", (0, 270, 260, 630)),
    "wietrznia": ("odm_wietrznia-sampled-0_7", "wietrznia", (0, 60, 480, 300)),
    "walter": ("walter", "walter", (0, 0, 197, 241)), "toledo": ("odm_data_toledo", "toledo", (0, 0, 290, 372)),
    "jwcate": ("drone_dataset_jwcate-roads", "jwcate", (0, 0, 365, 177)),
    "aukerman": ("odm_data_aukerman-roads", "aukerman", (10, 90, 170, 230)),
    "sheffield": ("drone_dataset_sheffield_park_1", "sheffield", (70, 60, 180, 154))}
EPSG = {"kadluby": 32634}                 # clouds that do not say which coordinates they use
CELL, MIN_BUILDING, MIN_FALSE, MIN_HOLE = 0.5, 12.0, 12.0, 4.0            # m, m2
MISSED, COMPLETE = .5, .9
OPEN, GROUND, PLANT, BUILDING = 0, 1, 2, 3
CODE = np.zeros(256, np.uint8)
CODE[[2, 11]], CODE[[3, 4, 5]], CODE[6] = GROUND, PLANT, BUILDING


# ---------- counting ----------
def _strips_off(m):
    return nd.binary_opening(np.pad(m, 2), np.ones((3, 3)))[2:-2, 2:-2]


def _patches(m, min_m2):
    lab, _ = nd.label(m, np.ones((3, 3)))
    for i, s in enumerate(nd.find_objects(lab), 1):
        p = lab[s] == i
        if p.sum() * CELL ** 2 >= min_m2:
            y = np.argwhere(p) + [s[0].start, s[1].start]
            yield y, round(float(len(y) * CELL ** 2), 1), [round(float(v), 1) for v in (y.mean(0) + .5) * CELL]


def count(xy, truth, ours):
    """xy: metres, truth: OPEN ... BUILDING per point, ours: True where the result says building."""
    ij = np.floor((xy - xy.min(0)) / CELL).astype(np.int64)
    shp = tuple(ij.max(0) + 1)
    q = ij[:, 0] * shp[1] + ij[:, 1]

    def cells(w=None):
        return np.bincount(q, weights=w, minlength=shp[0] * shp[1]).reshape(shp)

    n, true = cells(), truth == BUILDING
    kinds = np.stack([cells(truth == c) for c in range(4)])
    T = kinds[BUILDING] > .5 * n
    got = T & (cells(true & ours) >= .5 * np.maximum(kinds[BUILDING], 1))
    extra = _strips_off((cells(ours) > .5 * n) & ~T)
    buildings, false, left_open = [], [], []
    for y, m2, at in _patches(T, MIN_BUILDING):
        m = np.zeros(shp, bool)
        m[y[:, 0], y[:, 1]] = True
        share = float(got[m].mean())
        holes = [{"m2": h, "at": w} for _, h, w in _patches(_strips_off(m & ~got), MIN_HOLE)] if share >= MISSED else []
        buildings.append({"m2": m2, "at": at, "found": round(share, 3), "holes": holes})
    for y, m2, at in _patches(extra, MIN_FALSE):
        most = int(kinds[:, y[:, 0], y[:, 1]].sum(1).argmax())
        joined = bool(nd.binary_dilation(T, iterations=2)[y[:, 0], y[:, 1]].any())
        if most == OPEN:
            left_open.append({"m2": m2, "at": at})
        else:
            false.append({"m2": m2, "at": at, "really": {GROUND: "ground", PLANT: "plants"}.get(most, "mixed"), "joined": joined})
    known = truth != OPEN
    both, either = int((true & ours & known).sum()), int(((true | ours) & known).sum())
    return {"points": len(xy), "overlap": round(both / max(either, 1), 4), "buildings": buildings, "false": false, "open": left_open}


def total(res):
    b = [q for r in res.values() for q in r["buildings"]]
    holes = [h["m2"] for q in b for h in q["holes"]]
    return {"buildings": len(b), "missed": sum(q["found"] < MISSED for q in b), "complete": sum(q["found"] >= COMPLETE for q in b),
            "holes": len(holes), "holes_m2": round(sum(holes)), "false": sum(len(r["false"]) for r in res.values()),
            "false_m2": round(sum(f["m2"] for r in res.values() for f in r["false"])),
            "overlap": round(100 * float(np.mean([r["overlap"] for r in res.values()])), 1) if res else 0.}


# ---------- clouds and models ----------
def cut(src, box, epsg, out):
    """The piece without its classes (out.laz) and the true classes in the same order (out.npy)."""
    import laspy
    from pyproj import CRS
    las = laspy.read(src)
    if box:
        x, y = np.asarray(las.x), np.asarray(las.y)
        x, y = x - x.min(), y - y.min()
        las.points = las.points[(x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])].copy()
    truth = CODE[np.asarray(las.classification)]
    las.classification = np.zeros(len(truth), np.uint8)              # the classifier would use ground classes it finds
    if epsg and las.header.parse_crs() is None:
        las.header.add_crs(CRS.from_epsg(epsg))
    las.write(str(out) + ".laz")
    np.save(str(out) + ".npy", truth)
    return len(truth)


def _train_code():
    h = hashlib.sha1(json.dumps(EPSG).encode())
    for f in ("sptin_v4/building/building_model.py", "sptin_v4/building/object_judge.py", "dev/train_building_model.py",
              "dev/train_object_judge.py"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:10]


def _cells_of(job):
    from dev import train_building_model as tb
    path, box, n, nr, out = job
    got, names, _ = tb.cloud_cells(path, box, n, np.random.default_rng(nr))
    np.savez(out, names=names, **{f"{k}{i}": v for i, g in enumerate(got) for k, v in zip("Xy", g)})
    return Path(path).stem


def models(clouds, generated, work, log):
    """Both models without each place, and "none": without no place. Returns the folder."""
    import lightgbm as lgb  # noqa: F401  (fails early where it is missing)

    from dev import train_building_model as tb
    from dev import train_object_judge as tj
    out = work / f"models_{_train_code()}"
    out.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 2) // 2))      # for the two helpers below
    new = multiprocessing.get_context("spawn")
    places = list(dict.fromkeys(p for _, p, _ in tb.PLACES))
    jobs = [(clouds / f"{f}.laz", box, tb.PER_CLASS // sum(q[1] == p for q in tb.PLACES), i, out / f"cells_{f}.npz")
            for i, (f, p, box) in enumerate(tb.PLACES)]
    with ProcessPoolExecutor(2, new) as ex:
        for f in ex.map(_cells_of, [j for j in jobs if not j[4].exists()]):
            log(f"learned cells of {f}")
    for left in ["none", *places]:
        f = out / f"building_{left}.txt.gz"
        if f.exists():
            continue
        S = []
        for (_, place, _), j in zip(tb.PLACES, jobs):
            if place != left:
                d = np.load(j[4])
                names = [str(n) for n in d["names"]]
                S += [(d[f"X{i}"], d[f"y{i}"], places.index(place)) for i in range(sum(k[0] == "X" for k in d.files))]
        m, _ = tb.fit(S, names, len(places), np.random.default_rng(0))
        f.write_bytes(gzip.compress(m.model_to_string().encode(), 9, mtime=0))
        log(f"building model without {left}")
    # the judge learns from real clouds with shares of a model that did not know them, and from the generated places
    todo = [(g, out / "building_none.txt.gz", 0, out / f"generated__{g.stem}.npz") for g in generated]
    for f, place, box in tb.PLACES:
        piece = out / f"cloud_{f}"
        if not (out / f"real_{place}__{f}.npz").exists() and not Path(f"{piece}.laz").exists():
            cut(clouds / f"{f}.laz", box, EPSG.get(place), piece)
            _put_back(piece)
        todo.append((f"{piece}.laz", out / f"building_{place}.txt.gz", 0, out / f"real_{place}__{f}.npz"))
    with ProcessPoolExecutor(2, new) as ex:
        jobs = [ex.submit(tj.prepare, *t) for t in todo if not t[3].exists()]
        for i, j in enumerate(jobs, 1):
            j.result()
            if i % 6 == 0 or i == len(jobs):
                log(f"judge: {i} of {len(jobs)} clouds prepared")
        if any(not (out / f"judge_{p}.txt.gz").exists() for p in ["none", *places]):
            files = sorted(t[3] for t in todo)
            tables = list(ex.map(tj.table, files))
            for left in ["none", *places]:
                use = [i for i, f in enumerate(files) if not f.name.startswith(f"real_{left}__")]
                real = [files[i].name.startswith("real_") for i in use]
                m = [tj.learn([tables[i] for i in use], real, s) for s in range(tj.MODELS)]
                (out / f"judge_{left}.txt.gz").write_bytes(gzip.compress(tj.oj.JOIN.join(q.model_to_string() for q in m).encode(), 9, mtime=0))
            log(f"object judges, from {len(files)} clouds")
    return out


def _put_back(piece):
    """Training needs the classes in the file."""
    import laspy
    las = laspy.read(f"{piece}.laz")
    las.classification = np.array([0, 2, 5, 6], np.uint8)[np.load(f"{piece}.npy")]
    las.write(f"{piece}.laz")


def seen(cloud, generated):
    """Generated places that lie on this cloud: the judge has learned them, so the score there is too good."""
    import laspy

    def box(f):
        with laspy.open(f) as r:
            return r.header.mins[:2], r.header.maxs[:2]

    lo, hi = box(cloud)
    return [g.stem for g in generated for a, b in [box(g)] if (a < hi).all() and (b > lo).all()]


# ---------- one run ----------
def one(piece, folder, left):
    """In its own process: the whole classifier on one piece with the models that do not know the place."""
    import logging

    from sptin_v4 import config as C
    from sptin_v4 import run_v4 as run
    from sptin_v4.building import building_model as bm
    from sptin_v4.building import object_judge as oj
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    C.WRITE_DEBUG_PNGS = False
    bm.MODEL, oj.MODEL = Path(folder) / f"building_{left}.txt.gz", Path(folder) / f"judge_{left}.txt.gz"
    assert bm.MODEL.exists() and oj.MODEL.exists(), "models are missing"
    print("RESULT", run.run_v4(piece))


def classify(name, piece, folder, left, work, workers):
    t0, log = time.time(), work / "logs" / f"{name}.log"
    env = dict(os.environ, SPTIN_HOME=str(work / "home"), SPTIN_NO_SPT="1", MPLBACKEND="Agg", SPTIN_WORKERS=str(workers),
               OMP_NUM_THREADS=str(workers))
    with open(log, "w") as fh:
        rc = subprocess.run([sys.executable, __file__, "--one", f"{piece}.laz", str(folder), left], stdout=fh, stderr=subprocess.STDOUT,
                            env=env, cwd=ROOT).returncode
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith("RESULT ")]
    if rc or not lines:
        raise SystemExit(f"{name}: the run stopped, see {log}")
    result = lines[-1][7:]
    rep = json.loads((Path(result).parent / "run_summary.json").read_text())
    bm = rep.get("building_model", {})
    if "skipped" in bm or "skipped" in bm.get("object_judge", {}):
        raise SystemExit(f"{name}: the trained models did not run: {bm}")
    if not rep.get("bit_exact"):
        raise SystemExit(f"{name}: the result file differs from the input in more than the class")
    return result, {"map": rep.get("map_n_buildings", 0) if rep.get("map_ok") else 0, "seconds": round(time.time() - t0)}


def read(result):
    """Position, colour, height and class of every point, from the written file."""
    import laspy
    las = laspy.read(result)
    xyz = np.asarray(las.xyz)
    return xyz - xyz.min(0), np.c_[las.red, las.green, las.blue].astype(np.float32), np.asarray(las.classification)


def picture(xyz, rgb, truth, ours, r, out, before=None):
    """From above: photo, true buildings, (before,) result. Buildings red, M missed, H holes, F false."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = .25 if len(xyz) / np.prod(np.ptp(xyz[:, :2], axis=0)) > 40 else .5
    ij = np.floor(xyz[:, :2] / res).astype(int)
    shp = tuple(ij.max(0) + 1)
    o = np.argsort(xyz[:, 2], kind="stable")
    q, n = (ij[:, 0] * shp[1] + ij[:, 1])[o], shp[0] * shp[1]
    photo = np.ones((n, 3), np.float32)
    photo[q] = np.clip(rgb[o] / np.percentile(rgb[::20], 99), 0, 1)
    views = [("photo", None), ("true buildings", truth == BUILDING)] + ([("before", before)] if before is not None else []) + [("result", ours)]
    aspect = shp[1] / shp[0]
    fig, axes = plt.subplots(1, len(views), figsize=(7 * len(views), 7 * aspect + .5), dpi=110)
    for ax, (title, red) in zip(axes, views):
        img = photo.copy()
        if red is not None:
            top = np.zeros(n, bool)
            top[q] = red[o]
            grey = img.mean(1, keepdims=True)
            img = .35 * img + .3 * grey + .35
            img[top] = .3 * photo[top] + .7 * np.array([.9, .05, .05])
        ax.imshow(img.reshape(*shp, 3).transpose(1, 0, 2), origin="lower", extent=(0, shp[0] * res, 0, shp[1] * res))
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    marks = [(b["at"], "M") for b in r["buildings"] if b["found"] < MISSED] + [(h["at"], "H") for b in r["buildings"] for h in b["holes"]] \
        + [(f["at"], "F") for f in r["false"]]
    for (x, y), t in marks:
        axes[-1].text(x, y, t, ha="center", va="center", fontsize=8, weight="bold", color="black",
                      bbox={"boxstyle": "circle,pad=.15", "fc": {"M": "#4fc3f7", "H": "#ffee58", "F": "#ff9800"}[t], "ec": "black", "lw": .6})
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------- the comparison ----------
def _state(b):
    return "missed" if b["found"] < MISSED else "complete" if b["found"] >= COMPLETE else "partly"


def compare(old, new, say=print):
    """Names what changed. Returns "better", "worse", "mixed" or "same"."""
    a, b = total({k: old[k] for k in new}), total(new)
    good, bad = [], []
    for k, up, slack in (("missed", -1, 0), ("complete", 1, 0), ("holes", -1, 0), ("false", -1, 0), ("overlap", 1, .2)):
        d = (b[k] - a[k]) * up
        if abs(d) > slack:
            (good if d > 0 else bad).append(k)
    for p, r in new.items():
        q = old[p]
        if len(q["buildings"]) != len(r["buildings"]):
            say(f"  {p}: other true buildings than before, cannot be compared")
            continue
        for u, v in zip(q["buildings"], r["buildings"]):
            gone, now = (sum(h["m2"] for h in w["holes"]) for w in (u, v))
            if _state(u) != _state(v) or gone != now:
                say(f"  {p}: building of {v['m2']:.0f} m2 at {v['at']}: {_state(u)} {u['found']:.0%} -> {_state(v)} {v['found']:.0%}"
                    f", holes {gone:.0f} -> {now:.0f} m2")
        for one_, two, word in ((q["false"], r["false"], "no longer false"), (r["false"], q["false"], "newly false")):
            for f in one_:
                if not any(np.hypot(*np.subtract(f["at"], g["at"])) < max(5, f["m2"] ** .5) for g in two):
                    say(f"  {p}: {word}: {f['m2']:.0f} m2 of {f['really']} at {f['at']}")
        if q.get("map") != r.get("map"):
            say(f"  {p}: the building map has changed ({q.get('map')} -> {r.get('map')} outlines), score the old version again")
    return "mixed" if good and bad else "better" if good else "worse" if bad else "same"


def table(res, say=print):
    say(f"{'':18s}{'buildings':>10s}{'missed':>8s}{'complete':>10s}{'holes':>7s}{'false':>7s}{'overlap':>9s}")
    for p, r in [*res.items(), ("all", None)]:
        t = total(res if r is None else {p: r})
        say(f"{p:18s}{t['buildings']:10d}{t['missed']:8d}{t['complete']:10d}{t['holes']:7d}{t['false']:7d}{t['overlap']:8.1f} %")


def main() -> None:
    if sys.argv[1:2] == ["--one"]:
        one(*sys.argv[2:5])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clouds", type=Path)
    ap.add_argument("--generated", type=Path, required=True, help="folder made by dev/make_training_places.py")
    ap.add_argument("--work", type=Path, default=Path("score"))
    ap.add_argument("--only", default="", help="names of pieces, with commas between them")
    ap.add_argument("--own", action="append", default=[], metavar="NAME=FILE")
    ap.add_argument("--jobs", type=int, default=2, help="pieces side by side, about 6 GB each")
    ap.add_argument("--keep", metavar="NAME", help="keep this result as the one to beat")
    a = ap.parse_args()
    t0, work = time.time(), a.work.resolve()

    def log(s):
        print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)

    for d in ("pieces", "logs", "pictures", "classes", "home"):
        (work / d).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "home/cache/ground", ignore_errors=True)      # kept ground results do not notice changed code
    os.environ.update(SPTIN_HOME=str(work / "home"), SPTIN_NO_SPT="1", MPLBACKEND="Agg")
    generated = sorted(a.generated.resolve().glob("*.laz"))
    if len(generated) != 48:
        raise SystemExit(f"{a.generated}: 48 generated clouds expected, {len(generated)} found")
    clouds, own = a.clouds.resolve(), dict(o.split("=", 1) for o in a.own)
    folder = models(clouds, generated, work, log)

    names, todo = [n for n in a.only.split(",") if n] or [*PIECES, *own], []
    for n in names:
        src, place, box = (Path(own[n]).resolve(), None, None) if n in own else (clouds / f"{PIECES[n][0]}.laz", *PIECES[n][1:])
        piece = work / "pieces" / n
        if n in own or not Path(f"{piece}.npy").exists():
            cut(src, box, EPSG.get(place), piece)
        if n in own and seen(src, generated):
            log(f"CAREFUL: {n} lies on learned places ({', '.join(seen(src, generated))}), its score is too good")
        todo.append((n, piece, place or "none"))

    def go(t):
        n, piece, left = t
        result, info = classify(n, piece, folder, left, work, max(1, (os.cpu_count() or 2) // a.jobs))
        return n, piece, result, info

    res = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        for n, piece, result, info in ex.map(go, sorted(todo, key=lambda t: -os.path.getsize(f"{t[1]}.laz"))):
            xyz, rgb, cls = read(result)
            truth, ours = np.load(f"{piece}.npy"), cls == 6
            res[n] = {**count(xyz[:, :2], truth, ours), **info}
            old = work / "classes" / f"{n}.npy"                    # the version to beat
            picture(xyz, rgb, truth, ours, res[n], work / "pictures" / f"{n}.png", np.load(old) == 6 if old.exists() and not a.keep else None)
            if a.keep:
                np.save(old, cls)
            log(f"{n}: classified in {info['seconds']} s")
    res = {n: res[n] for n in names}
    (work / "score.json").write_text(json.dumps(res, indent=1))
    public, mine = {n: r for n, r in res.items() if n not in own}, {n: r for n, r in res.items() if n in own}
    print()
    for r in (public, mine):
        if r:
            table(r)
            print()
    if public and TO_BEAT.exists() and not a.keep:
        best = json.loads(TO_BEAT.read_text())
        known = {n: r for n, r in public.items() if n in best["pieces"]}
        print(f"compared with {best['name']}:")
        t = total({n: best["pieces"][n] for n in known})
        print("  it had " + ", ".join(f"{k} {v}" for k, v in t.items()))
        print(f"-> {compare(best['pieces'], known).upper()}")
    if a.keep:
        if set(public) != set(PIECES):
            raise SystemExit("--keep needs all public pieces")
        for r in public.values():
            r.pop("seconds", None)
        TO_BEAT.write_text(json.dumps({"name": a.keep, "total": total(public), "pieces": public}, indent=1) + "\n")
        print(f"kept as the result to beat: {TO_BEAT}")
    print(f"pictures: {work / 'pictures'}, every building: {work / 'score.json'}")


if __name__ == "__main__":
    main()
