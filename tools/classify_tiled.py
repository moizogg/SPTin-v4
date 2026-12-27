"""Classify a cloud too big for memory in overlapping tiles, then write ONE output in the original order.

    python -m tools.classify_tiled /path/big.laz [--spt] [--copy-to DIR] [--halo 40] [--max-tile-mpts 45]

1. Plan: a 10 m point-count map of the file picks the largest square tiles whose points, overlap
   included, stay under --max-tile-mpts (default: what fits in RAM, capped at 45 M).
2. Cut: one streaming pass writes each tile plus a --halo metre overlap on every side.
3. Classify: the GPU runs SPT tile after tile while --jobs tiles (default 2) are classified on the CPU at
   the same time, each with its share of the cores; every line is tagged with its tile.
4. Merge: every point takes the class from the tile whose CORE holds it (the overlap is only context,
   so roofs and crowns on a tile edge are seen whole), written into a copy of the original file:
   same points, same order, only the classification changed (bit-exact check at the end).
Resumable: <out>/<stem>_tiles/checkpoint.json records the plan, the cut tiles and every finished tile, and
cached SPT results are reused, so running the same command again after a crash continues where it stopped.
With --backup DIR every finished tile is also copied to DIR (e.g. a mounted drive): the same command on a NEW
machine then takes the finished tiles from there, cuts the file again and only classifies the rest.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sptin_v4 import config as C  # noqa: E402
from sptin_v4.parallel import _laz_kw  # noqa: E402

CHUNK = 5_000_000


def _fmt(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _avail_gb() -> float:
    try:
        return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    except (OSError, IndexError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------------------
# Overall progress: one line every 10 s with the phase, tiles done and the time left for the WHOLE job.
# Until real speeds are measured it uses typical rates (L4 + 12 cores, from the 61.6 M Multan run).
# --------------------------------------------------------------------------------------
import re as _re
import threading as _th

OV = {"phase": "planning", "t0": time.time(), "n": 0, "read": 0, "cut": 0, "halo_n": 0, "jobs": 2, "spt": True,
      "tiles": {}, "spt_rows": [], "cpu_rows": [], "merge_t0": None,
      "phase_t0": time.time()}
RATE = {"read": 2.5e6, "cut": 1.2e6, "spt": 6.5e4, "cpu": 1.6e5, "merge": 1.0e6}   # points per second
_PCT = _re.compile(r"\]\s*(\d+)%\s*\|")
_SPT = _re.compile(r"tiles (\d+) of <= (\d+)")


def _ram_used_gb():
    try:
        m = open("/proc/meminfo").read()
        tot = int(m.split("MemTotal:")[1].split()[0]); av = int(m.split("MemAvailable:")[1].split()[0])
        return (tot - av) / 1e6, tot / 1e6
    except (OSError, IndexError, ValueError):
        return float("nan"), float("nan")


def _fit(rows, o_default, r_default):
    """Per-tile time = overhead + points / rate, fitted from finished tiles (rows of (points, seconds))."""
    o = o_default
    if len(rows) >= 2:
        o = max(2.0, min(o_default * 2, min(sec for _, sec in rows)))
    pts = sum(c for c, _ in rows)
    if pts < 3e6:
        return o, r_default
    work = sum(max(sec - o, 0.5) for _, sec in rows)
    return o, pts / max(work, 1.0)


def _eta():
    n = max(OV["n"], 1)
    now = time.time()
    el_phase = now - OV["phase_t0"]
    T = OV["tiles"]
    hn = OV["halo_n"] or 1.15 * n
    jobs = max(OV["jobs"], 1)
    o_spt, r_spt = _fit(OV["spt_rows"], 14.0, RATE["spt"])
    o_cpu, r_cpu = _fit(OV["cpu_rows"], 5.0, RATE["cpu"] / jobs)       # one job's speed
    merge = n / RATE["merge"]
    ntiles = len(T) or max(1, int(hn / 4e7))
    if OV["phase"] in ("planning", "cutting"):
        if OV["phase"] == "planning":
            r = OV["read"] / el_phase if OV["read"] > 5e6 else RATE["read"]
            rest = (n - OV["read"]) / r + hn / RATE["cut"]
            frac = OV["read"] / n * 0.05
        else:
            r = OV["cut"] / el_phase if OV["cut"] > 5e6 else RATE["cut"] / 1.15
            rest = (n - OV["cut"]) / r
            frac = 0.05 + OV["cut"] / n * 0.1
        spt_all = (ntiles * o_spt + hn / r_spt) if OV["spt"] else 0.0
        cpu_all = (ntiles * o_cpu + hn / r_cpu) / jobs
        return rest + max(spt_all, cpu_all) + merge, frac
    if OV["phase"] == "tiles":
        rem_spt = sum(o_spt * (1 - v["sptf"]) + v["cnt"] * (1 - v["sptf"]) / r_spt
                      for v in T.values() if v["sptf"] < 1) if OV["spt"] else 0.0
        rem_cpu_all = sum(o_cpu * (1 - v["cpu"]) + v["cnt"] * (1 - v["cpu"]) / r_cpu
                          for v in T.values() if v["cpu"] < 1)
        last = [v for v in T.values() if v["sptf"] < 1]
        tail = (o_cpu + max(v["cnt"] for v in last) / r_cpu) if last else 0.0
        rem = max(rem_cpu_all / jobs, rem_spt + tail) + merge
        tot_work = sum(o_cpu + v["cnt"] / r_cpu for v in T.values())
        done_work = sum((o_cpu + v["cnt"] / r_cpu) * v["cpu"] for v in T.values())
        return rem, 0.15 + 0.75 * done_work / max(tot_work, 1e-6)
    if OV["phase"] == "merging":
        return max(merge - el_phase, 10), 0.9 + 0.1 * min(el_phase / merge, 0.95)
    return 0.0, 1.0


def _ticker(beat=10.0):
    while OV["phase"] != "done":
        time.sleep(beat)
        if OV["phase"] == "done":
            break
        left, frac = _eta()
        el = time.time() - OV["t0"]
        T = OV["tiles"]
        used, tot = _ram_used_gb()
        bar = "#" * int(frac * 20) + "." * (20 - int(frac * 20))
        extra = ""
        if OV["phase"] == "planning":
            extra = f"reading {OV['read'] / 1e6:.0f}/{OV['n'] / 1e6:.0f} M"
        elif OV["phase"] == "cutting":
            extra = f"cutting {OV['cut'] / 1e6:.0f}/{OV['n'] / 1e6:.0f} M"
        elif OV["phase"] == "tiles":
            run = [f"{k[0]},{k[1]} {100 * v['cpu']:.0f}%" for k, v in T.items() if 0 < v["cpu"] < 1]
            extra = (f"SPT {sum(v['sptf'] >= 1 for v in T.values())}/{len(T)} | classified "
                     f"{sum(v['cpu'] >= 1 for v in T.values())}/{len(T)}" + (f" | running {', '.join(run)}" if run else ""))
        elif OV["phase"] == "merging":
            extra = "writing the merged output"
        print(f"=== OVERALL [{_fmt(el)}] [{bar}] {100 * frac:3.0f}% | {OV['phase']}: {extra} | ~{_fmt(left)} left "
              f"| RAM {used:.0f}/{tot:.0f} GB ===", flush=True)


def _phase(name):
    OV["phase"] = name
    OV["phase_t0"] = time.time()


def _tile_ids(x, y, x0, y0, size, nx, ny):
    tx = np.clip(np.floor((x - x0) / size).astype(np.int64), 0, nx - 1)
    ty = np.clip(np.floor((y - y0) / size).astype(np.int64), 0, ny - 1)
    return tx, ty


def plan(src: str, halo: float, cap: int):
    import laspy
    with laspy.open(src) as f:
        h = f.header
        x0, y0, x1, y1 = float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1])
        n = int(h.point_count)
        OV["n"] = n
        b = 10.0
        hx, hy = int((x1 - x0) // b) + 1, int((y1 - y0) // b) + 1
        hist = np.zeros((hy, hx), np.int64)
        done = 0
        for ch in f.chunk_iterator(CHUNK):
            ix = np.minimum(((np.asarray(ch.x) - x0) // b).astype(np.int64), hx - 1)
            iy = np.minimum(((np.asarray(ch.y) - y0) // b).astype(np.int64), hy - 1)
            np.add.at(hist, (iy, ix), 1)
            done += len(ch)
            OV["read"] = done
    cs = np.pad(hist, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def box(r0, r1, c0, c1):
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, hy), min(c1, hx)
        return int(cs[r1, c1] - cs[r0, c1] - cs[r1, c0] + cs[r0, c0]) if r1 > r0 and c1 > c0 else 0

    span = max(x1 - x0, y1 - y0)
    hb = int(math.ceil(halo / b))
    for k in range(1, 200):
        size = math.ceil(span / k / b) * b
        nx, ny = int(math.ceil((x1 - x0 + 1e-6) / size)), int(math.ceil((y1 - y0 + 1e-6) / size))
        sb = int(size // b)
        worst = max(box(j * sb - hb, (j + 1) * sb + hb, i * sb - hb, (i + 1) * sb + hb)
                    for i in range(nx) for j in range(ny))
        if worst <= cap:
            return dict(x0=x0, y0=y0, size=size, nx=nx, ny=ny, n=n, worst=worst)
    raise SystemExit("could not find a tiling under the point cap")


def cut(src: str, p: dict, halo: float, tdir: str, stem: str):
    import laspy
    os.makedirs(tdir, exist_ok=True)
    x0, y0, size, nx, ny = p["x0"], p["y0"], p["size"], p["nx"], p["ny"]
    tiles = [(i, j) for j in range(ny) for i in range(nx)]
    paths = {t: os.path.join(tdir, f"{stem}_t{t[0]}_{t[1]}.laz") for t in tiles}
    with laspy.open(src) as f:
        writers = {t: laspy.open(paths[t], mode="w", header=copy.deepcopy(f.header), **_laz_kw(paths[t]))
                   for t in tiles}
        counts = {t: 0 for t in tiles}
        done = 0
        for ch in f.chunk_iterator(CHUNK):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            for (i, j) in tiles:
                s = ((x >= x0 + i * size - halo) & (x < x0 + (i + 1) * size + halo) &
                     (y >= y0 + j * size - halo) & (y < y0 + (j + 1) * size + halo))
                if s.any():
                    writers[(i, j)].write_points(ch[s])
                    counts[(i, j)] += int(s.sum())
            done += len(ch)
            OV["cut"] = done
        for w in writers.values():
            w.close()
    keep = []
    for t in tiles:
        if counts[t] == 0:
            os.remove(paths[t])
        else:
            keep.append((t, paths[t], counts[t]))
    return keep


def merge(src: str, p: dict, results: dict, out_path: str):
    import laspy
    from sptin_v4.io_out import verify_bit_exact, write_classified
    x0, y0, size, nx, ny = p["x0"], p["y0"], p["size"], p["nx"], p["ny"]
    print("   merge: reading tile ids of the original points ...", flush=True)
    tid = np.empty(p["n"], np.int32)
    pos = 0
    with laspy.open(src) as f:
        for ch in f.chunk_iterator(CHUNK):
            tx, ty = _tile_ids(np.asarray(ch.x), np.asarray(ch.y), x0, y0, size, nx, ny)
            tid[pos:pos + len(ch)] = ty * nx + tx
            pos += len(ch)
    cls = np.full(p["n"], C.CLS_UNCLASSIFIED, np.uint8)
    order = np.argsort(tid, kind="stable")          # original indices grouped by tile, original order kept
    starts = np.searchsorted(tid[order], np.arange(nx * ny + 1))
    for (i, j), tile_out in results.items():
        k = j * nx + i
        idx = order[starts[k]:starts[k + 1]]
        t = laspy.read(tile_out, **_laz_kw(tile_out))
        tx, ty = _tile_ids(np.asarray(t.x), np.asarray(t.y), x0, y0, size, nx, ny)
        core = (tx == i) & (ty == j)
        if int(core.sum()) != len(idx):
            raise SystemExit(f"tile {i},{j}: {int(core.sum())} core points in the output but {len(idx)} in the original")
        cls[idx] = np.asarray(t.classification)[core]
        print(f"   merge: tile {i},{j}: {len(idx):,} points", flush=True)
        del t
    print("   merge: writing the output (original file with new classes) ...", flush=True)
    out_path = write_classified(src, out_path, cls)
    ok = verify_bit_exact(src, out_path)
    return out_path, ok, cls


def _save(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh)
    os.replace(tmp, path)


def _copy(src: str, dst: str) -> None:
    """Copy under a temporary name first, so a stopped copy never looks like a finished one."""
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


def restore(backup: str, ck: str, src_id: dict) -> None:
    """New machine: put the finished tiles and the checkpoint from the backup folder back in place."""
    b = os.path.join(backup, "checkpoint.json")
    if os.path.exists(ck) or not os.path.exists(b):
        return
    state = json.load(open(b))
    if state.get("src_id") != src_id:
        print("   backup belongs to another file or overlap: not used")
        return
    done = {}
    for key, out in state.get("done", {}).items():
        saved = os.path.join(backup, os.path.basename(out))
        if os.path.exists(saved):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            _copy(saved, out)
            summ = os.path.join(backup, Path(os.path.dirname(out)).name + ".json")
            for saved, name in ((summ, "run_summary.json"), (summ[:-len(".json")] + "_doubts.npz", "doubts.npz")):
                if os.path.exists(saved):
                    _copy(saved, os.path.join(os.path.dirname(out), name))
            done[key] = out
    state["done"] = done
    _save(ck, state)
    print(f"   BACKUP found: {len(done)} finished tiles taken from {backup}", flush=True)


def _stream(cmd, tag, env, on_line=None):
    """Run a child, print its lines with a tile tag; return the exit code."""
    pr = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1)
    for ln in pr.stdout:
        ln = ln.rstrip()
        if ln:
            print(f"[{tag}] {ln}", flush=True)
            if on_line:
                on_line(ln)
    return pr.wait()


def run_tiles(tiles, spt: bool, jobs: int, t0: float, ck: str, state: dict, backup: str = "") -> dict:
    """SPT for tile after tile on the GPU (one thread) while up to `jobs` tiles are classified on the CPU."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    done = {}
    for key, out in state.get("done", {}).items():
        if os.path.exists(out):
            done[tuple(int(v) for v in key.split(","))] = out
    if done:
        print(f"   skipping {len(done)} tiles finished before: {sorted(done)}", flush=True)
    todo = [it for it in tiles if it[0] not in done]
    for t, _, cnt in tiles:
        fin = 1.0 if t in done else 0.0
        OV["tiles"][t] = {"cnt": cnt, "cpu": fin, "sptf": 1.0 if (fin or not spt) else 0.0}
    OV["jobs"], OV["spt"] = jobs, spt
    _phase("tiles")
    ready = {t: threading.Event() for t, _, _ in tiles}
    spt_failed = set()
    base = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    # SPT: bigger sub-tiles (5 M points incl. its 20 m overlap instead of 2 M) read far fewer overlap points
    # on dense clouds; it still splits a sub-tile if the GPU runs out of memory
    base.setdefault("SPTIN_SPT_TARGET_PTS", "5e6")
    # and a 10 m context margin instead of 20 m: on dense clouds SPT then reads ~1.5x the points it labels, not ~2.5x
    base.setdefault("SPTIN_SPT_HALO", "10")
    share = str(max(1, (os.cpu_count() or 2) // max(1, jobs)))
    cpu_env = dict(base, SPTIN_WORKERS=share, OMP_NUM_THREADS=share)     # OMP: LightGBM, else the tiles fight over the cores
    total = sum(c for _, _, c in tiles)
    lock = threading.Lock()
    prog = {"pts": sum(c for t, _, c in tiles if t in done), "n": len(done)}
    prog["pts0"] = prog["pts"]

    def gpu():
        for t, path, cnt in todo:
            ts = time.time()

            def on_spt(ln, t=t):
                if "SPT (DALES)" in ln and OV["tiles"][t]["sptf"] < 0.3:
                    OV["tiles"][t]["sptf"] = 0.3
                m = _SPT.search(ln)
                if m and int(m.group(2)):
                    OV["tiles"][t]["sptf"] = max(OV["tiles"][t]["sptf"], 0.3 + 0.7 * min(int(m.group(1)) / int(m.group(2)), 0.99))
            rc = _stream([sys.executable, "-m", "tools.classify", path, "--spt", "--spt-only", "--copy-to", "",
                          "--beat", "30"], f"SPT {t[0]},{t[1]}", base, on_spt)
            OV["tiles"][t]["sptf"] = 1.0
            OV["spt_rows"].append((cnt, time.time() - ts))
            if rc != 0:
                spt_failed.add(t)
            ready[t].set()

    if spt:
        threading.Thread(target=gpu, daemon=True).start()
    else:
        for e in ready.values():
            e.set()

    def cpu(item):
        t, path, cnt = item
        ready[t].wait()
        tag = f"tile {t[0]},{t[1]}"
        tc = time.time()

        def on_cpu(ln, t=t):
            m = _PCT.search(ln)
            if m:
                OV["tiles"][t]["cpu"] = max(OV["tiles"][t]["cpu"], min(int(m.group(1)) / 100.0, 0.99))
        rc = _stream([sys.executable, "-m", "tools.classify", path, "--copy-to", "", "--beat", "30", "--no-check-page"],
                     tag, cpu_env, on_cpu)
        OV["tiles"][t]["cpu"] = 1.0
        OV["cpu_rows"].append((cnt, time.time() - tc))
        summ = os.path.join(C.OUT_ROOT, Path(path).stem, "run_summary.json")
        if rc != 0 or not os.path.exists(summ):
            # a scrap at the edge of the scan (a handful of points) can be too little to work with: it must
            # not stop the whole cloud. Anything bigger is a real error.
            if cnt > max(2000, total // 1000):
                raise RuntimeError(f"tile {t} with {cnt:,} points failed (exit {rc})")
            from sptin_v4.io_out import write_classified
            os.makedirs(os.path.dirname(summ), exist_ok=True)
            out = write_classified(path, os.path.join(os.path.dirname(summ), Path(path).stem + "_v4.laz"),
                                   np.full(cnt, C.CLS_UNCLASSIFIED, np.uint8))
            with open(summ, "w") as fh:
                json.dump({"output": out, "scrap": True, "points": cnt}, fh)
            print(f"   SCRAP: tile {t} has only {cnt:,} points and could not be classified, left as unclassified", flush=True)
        out = json.load(open(summ))["output"]
        with lock:
            state.setdefault("done", {})[f"{t[0]},{t[1]}"] = out
            _save(ck, state)
            if backup:
                try:
                    _copy(out, os.path.join(backup, os.path.basename(out)))
                    _copy(summ, os.path.join(backup, Path(path).stem + ".json"))
                    if os.path.exists(os.path.join(os.path.dirname(summ), "doubts.npz")):
                        _copy(os.path.join(os.path.dirname(summ), "doubts.npz"), os.path.join(backup, Path(path).stem + "_doubts.npz"))
                    _copy(ck, os.path.join(backup, "checkpoint.json"))
                except OSError as exc:      # e.g. drive full: the run itself goes on
                    print(f"   BACKUP FAILED for tile {t}: {exc}", flush=True)
            prog["pts"] += cnt
            prog["n"] += 1
            left, _ = _eta()
            print(f"\n########## tiles done {prog['n']}/{len(tiles)} | {_fmt(time.time() - t0)} so far | about {_fmt(left)} left overall"
                  f"{' (SPT failed for this tile, classified without it)' if t in spt_failed else ''} ##########\n", flush=True)
        return t, out

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        done.update(dict(ex.map(cpu, todo)))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--spt", action="store_true")
    ap.add_argument("--copy-to", default="")
    ap.add_argument("--halo", type=float, default=40.0, help="overlap on every side of a tile (m)")
    ap.add_argument("--max-tile-mpts", type=float, default=0, help="points per tile incl. overlap (M); 0 = from RAM")
    ap.add_argument("--keep-tiles", action="store_true")
    ap.add_argument("--backup", default="", help="folder that also gets every finished tile, to continue on a new machine")
    ap.add_argument("--jobs", type=int, default=2, help="tiles classified on the CPU at the same time")
    a = ap.parse_args()
    t0 = time.time()
    stem = Path(a.las).stem
    avail = _avail_gb()
    # tiles in memory at once: the CPU jobs at up to ~0.65 GB per million points each, the SPT step at half of that
    at_once = a.jobs + (0.5 if a.spt else 0)
    cap_m = a.max_tile_mpts or max(5.0, min(45.0, 0.75 * avail / 0.65 / at_once if avail == avail else 20.0))
    print(f"{stem}: tiled run | {os.cpu_count()} cores, RAM free {avail:.0f} GB | {a.jobs} tiles on the CPU at once"
          f"{' + SPT on the GPU alongside' if a.spt else ''} -> up to {cap_m:.0f} M points per tile (overlap {a.halo:.0f} m)")

    OV["t0"] = t0
    OV["jobs"], OV["spt"] = a.jobs, a.spt
    _th.Thread(target=_ticker, daemon=True).start()
    tdir = os.path.join(C.OUT_ROOT, f"{stem}_tiles")
    os.makedirs(tdir, exist_ok=True)
    ck = os.path.join(tdir, "checkpoint.json")
    src_id = {"src": os.path.abspath(a.las), "bytes": os.path.getsize(a.las), "halo": a.halo}
    if a.backup:
        os.makedirs(a.backup, exist_ok=True)
        restore(a.backup, ck, src_id)
    state = json.load(open(ck)) if os.path.exists(ck) else {}
    if state.get("src_id") == src_id and state.get("tiles"):
        p = state["plan"]
        tiles = [(tuple(t), path, cnt) for t, path, cnt in state["tiles"]]
        if all(os.path.exists(path) for _, path, _ in tiles):
            print(f"   RESUMING from checkpoint: {len(tiles)} tiles already cut, "
                  f"{len(state.get('done', {}))} already classified")
        else:
            print(f"   RESUMING: {len(state.get('done', {}))} tiles already classified, cutting the file again", flush=True)
            OV["n"] = p["n"]
            _phase("cutting")
            tiles = cut(a.las, p, a.halo, tdir, stem)
            state["tiles"] = [[list(t), path, cnt] for t, path, cnt in tiles]
            _save(ck, state)
    else:
        state = {}
    if not state:
        _phase("planning")
        p = plan(a.las, a.halo, int(cap_m * 1e6))
        print(f"   {p['n']:,} points -> {p['nx']} x {p['ny']} tiles of {p['size']:.0f} m "
              f"(largest tile with overlap {p['worst'] / 1e6:.1f} M points)")
        _phase("cutting")
        OV["halo_n"] = 0
        tiles = cut(a.las, p, a.halo, tdir, stem)
        state = {"src_id": src_id, "plan": p, "tiles": [[list(t), path, cnt] for t, path, cnt in tiles], "done": {}}
        _save(ck, state)
        print(f"   {len(tiles)} tiles with points | {_fmt(time.time() - t0)} so far | checkpoint: {ck}")

    from sptin_v4.voters.map_voter import prefetch
    print("   " + prefetch(a.las), flush=True)         # once for the whole cloud, the tiles take it from there
    OV["n"] = p["n"]
    OV["halo_n"] = sum(c for _, _, c in tiles)
    results = run_tiles(tiles, a.spt, a.jobs, t0, ck, state, a.backup)
    _phase("merging")

    print(f"\n########## merging {len(results)} tiles ##########", flush=True)
    ext = os.path.splitext(a.las)[1].lower() or ".laz"
    out_dir = os.path.join(C.OUT_ROOT, stem)
    os.makedirs(out_dir, exist_ok=True)
    out_path, ok, cls = merge(a.las, p, results, os.path.join(out_dir, f"{stem}_v4{ext}"))
    _phase("done")
    names = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building",
             14: "wire", 15: "tower", 17: "bridge", 20: "fence", 64: "pole"}
    u, c = np.unique(cls, return_counts=True)
    print(f"\n=== {stem}: done in {(time.time() - t0) / 60:.1f} min ===")
    print("classes: " + "  ".join(f"{names.get(int(v), v)} {100 * n / len(cls):.1f}%" for v, n in zip(u, c)))
    print(f"bit-exact (only the class changed): {'PASS' if ok else 'FAIL'}")
    print(f"LAZ: {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")
    try:
        from tools.check_buildings import make, report
        print(report(make({t: os.path.join(os.path.dirname(f), "doubts.npz") for t, f in results.items()}, out_path, p)))
    except Exception as exc:  # noqa: BLE001
        print(f"check page: could not be made, the result itself is fine: {exc!r}")
    if a.copy_to:
        os.makedirs(a.copy_to, exist_ok=True)
        dst = os.path.join(a.copy_to, os.path.basename(out_path))
        shutil.copy2(out_path, dst)
        for q in ("_check.html", "_check.npz"):
            q = os.path.splitext(out_path)[0] + q
            if os.path.exists(q):
                shutil.copy2(q, a.copy_to)
        for t, path, _ in tiles:
            prev = os.path.join(C.OUT_ROOT, Path(path).stem, "classes_preview.png")
            if os.path.exists(prev):
                shutil.copy2(prev, os.path.join(a.copy_to, f"{Path(path).stem}_preview.png"))
        print(f"copied to {dst}")
    if ok and not a.keep_tiles:
        shutil.rmtree(tdir, ignore_errors=True)   # checkpoint and tiles go only after a good merge


if __name__ == "__main__":
    main()
