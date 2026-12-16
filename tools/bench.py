"""Test bench: every file + stress versions, in parallel, with a live progress bar.

    python -m tools.bench multan=/path/a.las cables=/path/b.las ... [--workers N] [--variants orig,half,tile,noisy,nocolor,shifted]

Stress versions (made from each file, written to <out>/inputs/):
    half     every second point (half density)
    tile     an 80 x 80 m crop from the middle
    noisy    +-3 cm random height noise
    nocolor  same points without RGB (only when the file has RGB)
    shifted  coordinates moved by (+500 km, +4000 km) through the header offset
Each version gets its own SPT cache, cut from the original file's cache (same points, same order), so SPT
votes everywhere. Every run is the full pipeline (run_v4) incl. the bit-exact check of the written LAZ.
Results: <out>/results.csv, <out>/contact_sheet.png, logs in <out>/logs/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sptin_v4 import config as C  # noqa: E402

STAGES = ["ground", "features", "rasters", "voters", "buildings", "vegetation_scores", "wires", "fences", "finalize",
          "write", "verify"]
ALL_VARIANTS = ["orig", "half", "tile", "noisy", "nocolor", "shifted"]


# ----------------------------------------------------------------------------- stress versions
def _parent_probs(stem: str) -> str | None:
    for d in C.EXPERT_CACHE_DIRS:
        for nm in (f"{stem}_dales_probs_f16.npy", f"{stem.replace(' ', '_')}_dales_probs_f16.npy"):
            p = os.path.join(d, nm)
            if os.path.exists(p):
                return p
    return None


def make_variant(name: str, src: str, kind: str, out_dir: str) -> tuple[str | None, str]:
    """Write one stress version; returns (path or None, note)."""
    import laspy

    if kind == "orig":
        return src, "original file"
    stem = Path(src).stem
    vstem = f"{name}_{kind}"
    dst = os.path.join(out_dir, f"{vstem}.las")
    las = laspy.read(src)
    n = len(las.points)
    keep = np.ones(n, bool)
    rng = np.random.default_rng(0)
    if kind == "half":
        keep[1::2] = False
        las.points = las.points[keep]
    elif kind == "tile":
        x, y = np.asarray(las.x), np.asarray(las.y)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        keep = (np.abs(x - cx) < 40) & (np.abs(y - cy) < 40)
        if keep.sum() < 1000:
            return None, "too few points in the middle tile"
        las.points = las.points[keep]
    elif kind == "noisy":
        dz = np.round(rng.normal(0, 0.03, n) / las.header.scales[2]).astype(np.int64)
        las.Z = (np.asarray(las.Z, np.int64) + dz).astype(np.asarray(las.Z).dtype)
    elif kind == "nocolor":
        to = {2: 0, 3: 1, 7: 6, 8: 6}.get(las.point_format.id)
        if to is None:
            return None, f"point format {las.point_format.id} has no RGB to remove"
        las = laspy.convert(las, point_format_id=to)
    elif kind == "shifted":
        # same raw integers, header offset moved: every coordinate shifts by (+500 km, +4000 km)
        import copy
        hdr = copy.deepcopy(las.header)
        hdr.offsets = np.asarray(hdr.offsets) + np.array([5.0e5, 4.0e6, 0.0])
        x0 = float(np.asarray(las.x).min())
        las = laspy.LasData(hdr, points=las.points.copy())
        if abs(float(np.asarray(las.x).min()) - x0 - 5.0e5) > 0.01:
            return None, "could not shift coordinates cleanly"
    las.write(dst)
    if kind == "shifted":
        chk = laspy.read(dst)
        if abs(float(np.asarray(chk.x).min()) - x0 - 5.0e5) > 0.01:
            return None, "shifted file did not keep its coordinates"
    pp = _parent_probs(stem)
    note = f"{int(keep.sum()):,} points"
    if pp is not None:
        probs = np.load(pp, mmap_mode="r")
        if probs.shape[0] == n:
            np.save(os.path.join(out_dir, f"{vstem}_dales_probs_f16.npy"), np.asarray(probs[keep], np.float16))
        else:
            note += " | SPT cache size mismatch, SPT abstains"
    else:
        note += " | no SPT cache for the original, SPT abstains"
    return dst, note


# ----------------------------------------------------------------------------- running
def _mem_available_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 12.0


def _n_points(path: str) -> int:
    import laspy
    with laspy.open(path) as f:
        return int(f.header.point_count)


class Job:
    def __init__(self, name: str, path: str, note: str):
        self.name, self.path, self.note = name, path, note
        self.stage = -1
        self.state = "waiting"
        self.t0 = self.t1 = None
        self.result: dict = {}


def run_job(job: Job, threads: int, log_dir: str, lock: threading.Lock) -> None:
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), NUMBA_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    job.state, job.t0 = "running", time.time()
    log = open(os.path.join(log_dir, f"{job.name}.log"), "w")
    p = subprocess.Popen([sys.executable, "-m", "sptin_v4.run_v4", job.path], cwd=str(ROOT), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    for line in p.stdout:
        log.write(line)
        tail = (tail + [line.rstrip()])[-30:]
        m = re.search(r"\[(\w+)\] \.\.\.", line)
        if m and m.group(1) in STAGES:
            with lock:
                job.stage = max(job.stage, STAGES.index(m.group(1)))
        elif line.startswith("Verifying"):
            with lock:
                job.stage = max(job.stage, STAGES.index("verify"))
    rc = p.wait()
    log.close()
    job.t1 = time.time()
    stem = Path(job.path).stem
    summ = os.path.join(C.OUT_ROOT, stem, "run_summary.json")
    res = {"file": job.name, "points": None, "seconds": round(job.t1 - job.t0), "status": "CRASH", "bit_exact": None,
           "spt": None, "note": job.note}
    if rc == 0 and os.path.exists(summ):
        s = json.load(open(summ))
        res.update(points=s.get("points"), bit_exact=s.get("bit_exact"),
                   status="OK" if s.get("bit_exact") else "BIT-EXACT FAIL",
                   spt="yes" if s.get("dales_ok") else "no")
        for c, v in (s.get("class_share") or {}).items():
            res[f"c{c}"] = round(100 * float(v), 1)
        res["peak_gb"] = s.get("peak_rss_gb")
        res["slowest"] = max((s.get("timings_s") or {"-": 0}).items(), key=lambda kv: kv[1])[0]
    else:
        err = [t for t in tail if "Error" in t or "error" in t]
        res["error"] = (err[-1] if err else (tail[-1] if tail else f"exit code {rc}"))[:160]
    with lock:
        job.result = res
        job.stage = len(STAGES)
        job.state = "done"


def contact_sheet(jobs: list[Job], out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pics = []
    for j in jobs:
        p = os.path.join(C.OUT_ROOT, Path(j.path).stem, "classes_preview.png")
        if os.path.exists(p):
            pics.append((j, p))
    if not pics:
        return
    cols = 3
    rows = (len(pics) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (j, p) in zip(axes.ravel(), pics):
        ax.imshow(plt.imread(p))
        r = j.result
        ax.set_title(f"{j.name} | {r.get('status')} | {r.get('seconds')} s | fence {r.get('c20', '-')}% "
                     f"bldg {r.get('c6', '-')}% cls1 {r.get('c1', '-')}%", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=60)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="name=path")
    ap.add_argument("--out", default="/content/bench")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    a = ap.parse_args()
    from tqdm import tqdm

    inp, logs = os.path.join(a.out, "inputs"), os.path.join(a.out, "logs")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    cpus = os.cpu_count() or 2
    kinds = [k for k in a.variants.split(",") if k in ALL_VARIANTS]
    srcs = [f.split("=", 1) for f in a.files]

    # 1. stress versions (in parallel)
    todo = [(nm, p, k) for nm, p in srcs for k in kinds]
    print(f"Making {len(todo)} test inputs on {cpus} cores ...")
    jobs: list[Job] = []
    with ThreadPoolExecutor(max_workers=min(cpus, len(todo))) as ex, tqdm(total=len(todo), desc="inputs", ncols=100) as bar:
        futs = {ex.submit(make_variant, nm, p, k, inp): (nm, k) for nm, p, k in todo}
        for f in futs:
            nm, k = futs[f]
            try:
                path, note = f.result()
            except Exception as exc:  # noqa: BLE001
                path, note = None, f"could not make: {type(exc).__name__}: {exc}"
            if path:
                jobs.append(Job(f"{nm}_{k}" if k != "orig" else nm, path, note))
            else:
                tqdm.write(f"  skip {nm}_{k}: {note}")
            bar.update(1)

    # 2. scheduling: biggest first; a file starts when a core is free and its estimated memory fits
    # beside the running ones (small files fill in next to big ones). The estimate per point is learnt
    # from each finished run's measured peak memory.
    sizes = {j.name: _n_points(j.path) for j in jobs}
    jobs.sort(key=lambda j: -sizes[j.name])
    mem = _mem_available_gb()
    budget = mem * 0.85
    per_pt = [1.6e-6]                      # GB per point, first guess
    slots = a.workers or cpus
    threads = max(1, cpus // min(slots, len(jobs)))
    print(f"Running {len(jobs)} files, up to {slots} at a time ({threads} threads each), {mem:.0f} GB RAM free")

    lock = threading.Lock()
    total = len(jobs) * len(STAGES)
    waiting = list(jobs)
    running: dict[str, float] = {}
    threads_list = []
    with tqdm(total=total, desc="bench", ncols=110,
              bar_format="{l_bar}{bar}| {elapsed}<{remaining} {postfix}") as bar:
        reported: set[str] = set()
        while True:
            # start what fits
            for j in list(waiting):
                if len(running) >= slots:
                    break
                est = sizes[j.name] * per_pt[0]
                if running and sum(running.values()) + est > budget:
                    continue
                waiting.remove(j)
                running[j.name] = est
                t = threading.Thread(target=run_job, args=(j, threads, logs, lock), daemon=True)
                t.start()
                threads_list.append(t)
            with lock:
                done_stages = sum(min(max(j.stage, 0), len(STAGES)) for j in jobs)
                now = [f"{j.name}:{STAGES[j.stage] if 0 <= j.stage < len(STAGES) else 'start'}"
                       for j in jobs if j.state == "running"]
                finished = [j for j in jobs if j.state == "done" and j.name not in reported]
            bar.n = done_stages
            bar.set_postfix_str(" | ".join(now)[:200])
            bar.refresh()
            for j in finished:
                r = j.result
                running.pop(j.name, None)
                if r.get("peak_gb") and sizes[j.name] > 1e5:
                    per_pt[0] = max(per_pt[0] * 0.5, 1.2 * r["peak_gb"] / sizes[j.name])
                mark = "OK " if r["status"] == "OK" else "!! "
                tqdm.write(f"{mark}{j.name:22s} {r['status']:15s} {r['seconds']:5d} s  "
                           + (f"fence {r.get('c20')}%  bldg {r.get('c6')}%  cls1 {r.get('c1')}%  spt {r.get('spt')}  "
                              f"peak {r.get('peak_gb', '?')} GB" if r["status"] != "CRASH" else r.get("error", "")))
                reported.add(j.name)
            if len(reported) == len(jobs):
                break
            time.sleep(1.0)

    # 3. results
    import pandas as pd
    df = pd.DataFrame([j.result for j in jobs])
    lead = ["file", "status", "seconds", "points", "peak_gb", "spt", "c1", "c2", "c3", "c4", "c5", "c6", "c20", "slowest", "note", "error"]
    df = df[[c for c in lead if c in df.columns]]
    df.to_csv(os.path.join(a.out, "results.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(df.drop(columns=[c for c in ("note",) if c in df.columns]).to_string(index=False))
    contact_sheet(jobs, os.path.join(a.out, "contact_sheet.png"))
    bad = df[df.status != "OK"]
    print(f"\n{len(df) - len(bad)}/{len(df)} OK. Results: {a.out}/results.csv, pictures: {a.out}/contact_sheet.png, logs: {a.out}/logs/")


if __name__ == "__main__":
    main()
