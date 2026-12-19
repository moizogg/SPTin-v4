"""A/B test of the AI voters: classify each test area four ways (spt / flair / both / none) and compare.

Runs in the PDAL environment; SPT runs in the SPT environment, FLAIR in Colab's own Python. Everything goes to /content (nothing written to Drive).

    python -m tools.voter_test swiss=/content/x/swiss.laz tile=/content/x/tile.laz ...

For each area it
  1. computes SPT (DALES) probabilities with the SPT environment, and checks they really exist,
  2. computes FLAIR-INC probabilities,
  3. classifies four copies of the file, one per set-up, a few at a time,
  4. prints a table, tree scores for both models, and saves a side-by-side top-view picture.
A status line with the time left is printed every 10 s.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = "/content/voter_test"
CACHE = os.path.join(WORK, "cache")                # SPTIN_CACHE for every child process
EXPERTS = os.path.join(CACHE, "experts")
OUT_ROOT = "/content/sptin_out"
PICS = os.path.join(WORK, "pics")
SPT_PY = os.environ.get("SPTPY", "/content/spt_env/bin/python")
FLAIR_PY = os.environ.get("FLAIRPY", "/usr/bin/python3")      # Colab's own Python (has torch)
CKPT = "/content/drive/MyDrive/sptin_cache/models/spt-2_dales.ckpt"
MODES = ("spt", "flair", "both", "none")

COLORS = {0: (255, 255, 255), 1: (150, 150, 150), 2: (139, 111, 78), 3: (144, 238, 144), 4: (34, 177, 76),
          5: (0, 110, 0), 6: (220, 30, 30), 14: (255, 230, 0), 15: (255, 0, 255), 20: (0, 190, 255),
          64: (120, 120, 255)}
NAMES = {1: "unclass", 2: "ground", 3: "low veg", 4: "med veg", 5: "high veg", 6: "building",
         14: "wire", 15: "tower", 20: "fence", 64: "pole"}

T0 = time.time()


def fmt(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def run(cmd, env, log_path, title, expect_s):
    """Run a command, log to a file, print a status line with time left every 10 s."""
    t = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(1)
            if int(time.time() - t) % 10 == 0:
                el = time.time() - t
                left = max(expect_s - el, 0) if el < expect_s else 0
                last = ""
                try:
                    last = [ln for ln in open(log_path).read().splitlines() if ln.strip()][-1][:90]
                except (OSError, IndexError):
                    pass
                print(f"   [{fmt(time.time() - T0)}] {title}: {fmt(el)} so far, ~{fmt(left) if left else 'almost done'} left | {last}",
                      flush=True)
    return p.returncode


def tail(path, n=15):
    try:
        return "\n".join(open(path).read().splitlines()[-n:])
    except OSError:
        return "(no log)"


def child_env(**extra):
    env = dict(os.environ, SPTIN_CACHE=CACHE, MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
               SPTIN_SPT_TARGET_PTS="5e6", SPTIN_SPT_HALO="10")
    env.pop("SPTIN_NO_SPT", None)
    env.update(extra)
    return env


def npoints(path):
    import laspy
    with laspy.open(path) as fh:
        return int(fh.header.point_count)


# ------------------------------------------------------------------ step 1 + 2: the two models
def spt_probs(area, src):
    out = os.path.join(EXPERTS, f"{area}_dales_probs_f16.npy")
    if os.path.exists(out):
        print(f"   {area}: SPT already cached")
        return out
    if not os.path.exists(SPT_PY):
        print(f"   {area}: NO SPT environment at {SPT_PY}")
        return None
    if not os.path.exists(CKPT):
        print(f"   {area}: NO SPT checkpoint at {CKPT}")
        return None
    n = npoints(src)
    lp = os.path.join(WORK, f"{area}_hag.log")
    rc = run([sys.executable, "-m", "tools.export_hag", src, "--out-dir", EXPERTS], child_env(), lp,
             f"{area} height for SPT", 10 + 4 * n / 1e6)
    if rc != 0:
        print(f"   {area}: height step FAILED\n{tail(lp)}")
        return None
    lp = os.path.join(WORK, f"{area}_spt.log")
    rc = run([SPT_PY, "tools/run_dales.py", src, "--ckpt", CKPT, "--out-dir", EXPERTS], child_env(), lp,
             f"{area} SPT on GPU", 30 + 6 * n / 1e6)
    if rc != 0 or not os.path.exists(out):
        print(f"   {area}: SPT FAILED (exit {rc})\n{tail(lp)}")
        return None
    return out


def flair_probs(area, src):
    out = os.path.join(EXPERTS, f"{area}_flair_probs_f16.npy")
    if os.path.exists(out):
        print(f"   {area}: FLAIR already cached")
        return out
    lp = os.path.join(WORK, f"{area}_flair.log")
    n = npoints(src)
    rc = run([FLAIR_PY, "-m", "tools.run_flair_cache", src, EXPERTS], child_env(), lp,
             f"{area} FLAIR on GPU", 20 + 3 * n / 1e6)
    if rc != 0 or not os.path.exists(out):
        print(f"   {area}: FLAIR FAILED (exit {rc})\n{tail(lp)}")
        return None
    return out


# ------------------------------------------------------------------ step 3: classify
def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def prepare(area, src, spt, flair):
    """One symlinked copy of the file per set-up, with only that set-up's model files beside it."""
    ext = Path(src).suffix
    jobs = []
    for m in MODES:
        stem = f"{area}_{m}"
        link(os.path.realpath(src), os.path.join(WORK, stem + ext))
        for kind, have, want in (("dales", spt, m in ("spt", "both")), ("flair", flair, m in ("flair", "both"))):
            p = os.path.join(EXPERTS, f"{stem}_{kind}_probs_f16.npy")
            if os.path.lexists(p):
                os.remove(p)
            if want and have:
                link(have, p)
        jobs.append((area, m, os.path.join(WORK, stem + ext)))
    return jobs


def classify(job, n):
    area, m, path = job
    stem = Path(path).stem
    summ = os.path.join(OUT_ROOT, stem, "run_summary.json")
    if os.path.exists(summ):
        os.remove(summ)
    extra = {"SPTIN_NO_SPT": "1"} if m in ("flair", "none") else {}
    lp = os.path.join(WORK, f"{stem}_classify.log")
    rc = run([sys.executable, "-m", "sptin_v4.run_v4", path], child_env(**extra), lp,
             f"classify {area}/{m}", 20 + 9 * n / 1e6)
    if rc != 0 or not os.path.exists(summ):
        print(f"   classify {area}/{m} FAILED\n{tail(lp)}")
        return None
    return json.load(open(summ))


def out_classes(area, m):
    import laspy
    d = os.path.join(OUT_ROOT, f"{area}_{m}")
    hits = sorted(f for f in os.listdir(d) if f.endswith((".laz", ".las")))
    hits = [f for f in hits if f.startswith(f"{area}_{m}_v4")] or hits
    return np.asarray(laspy.read(os.path.join(d, hits[0])).classification)


def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], dict):
            return obj[key]
        for v in obj.values():
            hit = find_key(v, key)
            if hit is not None:
                return hit
    return None


# ------------------------------------------------------------------ step 4: compare
def tree_scores(area, src, spt, flair):
    """Share of clearly green points >= 3 m above ground that each model calls vegetation."""
    import laspy
    hag_p = os.path.join(EXPERTS, f"{area}_hag_f32.npy")
    if not os.path.exists(hag_p):
        return "no height file"
    las = laspy.read(src)
    rgb = np.column_stack([las.red, las.green, las.blue]).astype(np.float32)
    exg = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb.sum(1), 1)
    sel = (exg > 0.08) & (np.load(hag_p) >= 3.0)
    parts = [f"{sel.sum():,} clearly green raised points:"]
    if spt:
        p = np.load(spt, mmap_mode="r")[sel].astype(np.float32)
        ok = np.isfinite(p).all(1)
        parts.append(f"SPT {np.mean(p[ok, 1] > p[ok, 7]):.0%}")
    if flair:
        p = np.load(flair, mmap_mode="r")[sel].astype(np.float32)
        ok = np.isfinite(p).all(1) & (np.abs(p[:, 0] - 0.5) + np.abs(p[:, 1] - 0.5) > 0)
        parts.append(f"FLAIR {np.mean(p[ok, 1] > p[ok, 0]):.0%}")
    return "  ".join(parts)


def picture(area, src, classes):
    import laspy
    from PIL import Image, ImageDraw
    las = laspy.read(src)
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    span = max(np.ptp(x), np.ptp(y))
    px = max(span / 900.0, 0.1)
    W, H = int(np.ptp(x) / px) + 1, int(np.ptp(y) / px) + 1
    c = ((x - x.min()) / px).astype(np.int64)
    r = ((y.max() - y) / px).astype(np.int64)
    order = np.argsort(z)                                   # highest point wins the pixel
    idx = np.full(H * W, -1, np.int64)
    idx[(r * W + c)[order]] = order
    has = idx >= 0
    panels = []
    if {"red", "green", "blue"} <= set(las.point_format.dimension_names):
        rgb = np.column_stack([las.red, las.green, las.blue]).astype(np.float32)
        rgb = (rgb / (256.0 if rgb.max() > 255 else 1.0)).clip(0, 255).astype(np.uint8)
        img = np.full((H * W, 3), 255, np.uint8)
        img[has] = rgb[idx[has]]
        panels.append(("RGB", img))
    lut = np.full((256, 3), 0, np.uint8)
    for k, col in COLORS.items():
        lut[k] = col
    for m in MODES:
        if m not in classes:
            continue
        img = np.full((H * W, 3), 255, np.uint8)
        img[has] = lut[classes[m][idx[has]]]
        panels.append((m, img))
    out = Image.new("RGB", (len(panels) * (W + 10), H), "white")
    for i, (t, im) in enumerate(panels):
        tile = Image.fromarray(im.reshape(H, W, 3))
        ImageDraw.Draw(tile).rectangle([0, 0, 110, 16], fill="white")
        ImageDraw.Draw(tile).text((4, 3), f"{area}: {t}", fill="black")
        out.paste(tile, (i * (W + 10), 0))
    p = os.path.join(PICS, f"{area}.jpg")
    out.save(p, quality=88)
    return p


# ------------------------------------------------------------------ main
def main(argv):
    areas = {}
    for a in argv:
        name, _, path = a.partition("=")
        if not os.path.exists(path):
            print(f"!! {name}: file not found: {path} (skipped)")
            continue
        areas[name] = path
    if not areas:
        raise SystemExit("no test areas found")
    for d in (WORK, EXPERTS, PICS, OUT_ROOT):
        os.makedirs(d, exist_ok=True)
    for a, p in list(areas.items()):                       # models and caches use the area name
        dst = os.path.join(WORK, a + Path(p).suffix.lower())
        link(os.path.abspath(p), dst)
        areas[a] = dst
    sizes = {a: npoints(p) for a, p in areas.items()}
    for a, p in areas.items():
        print(f"{a}: {sizes[a]:,} points  ({p})")

    print("\n== the two models, per area ==")
    spt, flair = {}, {}
    gpu = threading.Lock()                                  # one GPU job at a time
    def models(a):
        with gpu:
            spt[a] = spt_probs(a, areas[a])
        with gpu:
            flair[a] = flair_probs(a, areas[a])
    with cf.ThreadPoolExecutor(1) as ex:
        list(ex.map(models, areas))
    for a in areas:
        print(f"   {a}: SPT {'ok' if spt[a] else 'MISSING'} | FLAIR {'ok' if flair[a] else 'MISSING'}")

    print("\n== classification, four set-ups per area ==")
    jobs = [j for a in areas for j in prepare(a, areas[a], spt[a], flair[a])]
    try:
        free = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    except (OSError, IndexError, ValueError):
        free = 12.0
    big = max(sizes.values())
    par = int(max(1, min(4, (os.cpu_count() or 2) // 2, free * 0.8 // max(0.35 * big / 1e6, 0.5))))
    print(f"   {len(jobs)} runs, {par} at a time")
    res = {}
    with cf.ThreadPoolExecutor(par) as ex:
        futs = {ex.submit(classify, j, sizes[j[0]]): j for j in jobs}
        for f in cf.as_completed(futs):
            a, m, _ = futs[f]
            res[(a, m)] = f.result()
            print(f"   [{fmt(time.time() - T0)}] done {a}/{m}", flush=True)

    print("\n" + "=" * 96)
    print(f"{'area':7s} {'votes':6s} {'SPT used':>9s} {'FLAIR used':>11s} {'building':>9s} {'high veg':>9s} "
          f"{'unclass':>8s} {'bldg->veg vs none':>18s} {'veg->bldg vs none':>18s}")
    for a in areas:
        classes = {}
        for m in MODES:
            try:
                classes[m] = out_classes(a, m)
            except (OSError, IndexError):
                pass
        base = classes.get("none")
        for m in MODES:
            s = res.get((a, m))
            if s is None or m not in classes:
                print(f"{a:7s} {m:6s}  FAILED")
                continue
            rp = s.get("reports", s)
            sh = rp.get("class_share", {})
            g = lambda k: 100 * float(sh.get(str(k), sh.get(k, 0)))
            ds, fs = str(rp.get("dales_status", "?")), str(rp.get("flair_status", "?"))
            bv = vb = "-"
            if base is not None and m != "none":
                bv = f"{int(((base == 6) & np.isin(classes[m], (3, 4, 5))).sum()):,}"
                vb = f"{int((np.isin(base, (3, 4, 5)) & (classes[m] == 6)).sum()):,}"
            print(f"{a:7s} {m:6s} {('yes' if ds.startswith('ok') else 'no'):>9s} {('yes' if fs.startswith('ok') else 'no'):>11s} "
                  f"{g(6):8.1f}% {g(5):8.1f}% {g(1):7.1f}% {bv:>18s} {vb:>18s}")
        trust = find_key(res.get((a, "spt")) or {}, "spt_tree_trust")
        print(f"   tree score on {tree_scores(a, areas[a], spt[a], flair[a])}"
              + (f" | SPT trusted on this file: {trust.get('trusted')} ({trust.get('share') or 0:.0%})" if isinstance(trust, dict) else ""))
        if classes:
            print(f"   picture: {picture(a, areas[a], classes)}")
    print(f"\nall done in {fmt(time.time() - T0)}")


if __name__ == "__main__":
    main(sys.argv[1:])
