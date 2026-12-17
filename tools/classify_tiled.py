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
        b = 10.0
        hx, hy = int((x1 - x0) // b) + 1, int((y1 - y0) // b) + 1
        hist = np.zeros((hy, hx), np.int64)
        done = 0
        for ch in f.chunk_iterator(CHUNK):
            ix = np.minimum(((np.asarray(ch.x) - x0) // b).astype(np.int64), hx - 1)
            iy = np.minimum(((np.asarray(ch.y) - y0) // b).astype(np.int64), hy - 1)
            np.add.at(hist, (iy, ix), 1)
            done += len(ch)
            print(f"\r   planning: {done / 1e6:.0f} / {n / 1e6:.0f} M points read", end="", flush=True)
    print()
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
            print(f"\r   cutting tiles: {done / 1e6:.0f} / {p['n'] / 1e6:.0f} M points", end="", flush=True)
        for w in writers.values():
            w.close()
    print()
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


def _stream(cmd, tag, env):
    """Run a child, print its lines with a tile tag; return the exit code."""
    pr = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1)
    for ln in pr.stdout:
        ln = ln.rstrip()
        if ln:
            print(f"[{tag}] {ln}", flush=True)
    return pr.wait()


def run_tiles(tiles, spt: bool, jobs: int, t0: float, ck: str, state: dict) -> dict:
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
    ready = {t: threading.Event() for t, _, _ in tiles}
    spt_failed = set()
    base = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    cpu_env = dict(base, SPTIN_WORKERS=str(max(1, (os.cpu_count() or 2) // max(1, jobs))))
    total = sum(c for _, _, c in tiles)
    lock = threading.Lock()
    prog = {"pts": sum(c for t, _, c in tiles if t in done), "n": len(done)}
    prog["pts0"] = prog["pts"]

    def gpu():
        for t, path, _ in todo:
            rc = _stream([sys.executable, "-m", "tools.classify", path, "--spt", "--spt-only", "--copy-to", ""],
                         f"SPT {t[0]},{t[1]}", base)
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
        rc = _stream([sys.executable, "-m", "tools.classify", path, "--copy-to", ""], tag, cpu_env)
        summ = os.path.join(C.OUT_ROOT, Path(path).stem, "run_summary.json")
        if rc != 0 or not os.path.exists(summ):
            raise RuntimeError(f"tile {t} failed (exit {rc})")
        out = json.load(open(summ))["output"]
        with lock:
            state.setdefault("done", {})[f"{t[0]},{t[1]}"] = out
            _save(ck, state)
            prog["pts"] += cnt
            prog["n"] += 1
            el = time.time() - t0
            left = el / max(prog["pts"] - prog.get("pts0", 0), 1) * (total - prog["pts"])
            print(f"\n########## tiles done {prog['n']}/{len(tiles)} | {_fmt(el)} so far | about {_fmt(left)} left"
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
    ap.add_argument("--jobs", type=int, default=2, help="tiles classified on the CPU at the same time")
    a = ap.parse_args()
    t0 = time.time()
    stem = Path(a.las).stem
    avail = _avail_gb()
    # tiles in memory at once: the CPU jobs, plus one in the SPT step; ~0.3 GB per million points each
    at_once = a.jobs + (1 if a.spt else 0)
    cap_m = a.max_tile_mpts or max(8.0, min(45.0, 0.75 * avail / 0.3 / at_once if avail == avail else 20.0))
    print(f"{stem}: tiled run | {os.cpu_count()} cores, RAM free {avail:.0f} GB | {a.jobs} tiles on the CPU at once"
          f"{' + SPT on the GPU alongside' if a.spt else ''} -> up to {cap_m:.0f} M points per tile (overlap {a.halo:.0f} m)")

    tdir = os.path.join(C.OUT_ROOT, f"{stem}_tiles")
    os.makedirs(tdir, exist_ok=True)
    ck = os.path.join(tdir, "checkpoint.json")
    src_id = {"src": os.path.abspath(a.las), "bytes": os.path.getsize(a.las), "halo": a.halo}
    state = json.load(open(ck)) if os.path.exists(ck) else {}
    if state.get("src_id") == src_id and state.get("tiles"):
        p = state["plan"]
        tiles = [(tuple(t), path, cnt) for t, path, cnt in state["tiles"]]
        if all(os.path.exists(path) for _, path, _ in tiles):
            print(f"   RESUMING from checkpoint: {len(tiles)} tiles already cut, "
                  f"{len(state.get('done', {}))} already classified")
        else:
            state = {}
    else:
        state = {}
    if not state:
        p = plan(a.las, a.halo, int(cap_m * 1e6))
        print(f"   {p['n']:,} points -> {p['nx']} x {p['ny']} tiles of {p['size']:.0f} m "
              f"(largest tile with overlap {p['worst'] / 1e6:.1f} M points)")
        tiles = cut(a.las, p, a.halo, tdir, stem)
        state = {"src_id": src_id, "plan": p, "tiles": [[list(t), path, cnt] for t, path, cnt in tiles], "done": {}}
        _save(ck, state)
        print(f"   {len(tiles)} tiles with points | {_fmt(time.time() - t0)} so far | checkpoint: {ck}")

    results = run_tiles(tiles, a.spt, a.jobs, t0, ck, state)

    print(f"\n########## merging {len(results)} tiles ##########", flush=True)
    ext = os.path.splitext(a.las)[1].lower() or ".laz"
    out_dir = os.path.join(C.OUT_ROOT, stem)
    os.makedirs(out_dir, exist_ok=True)
    out_path, ok, cls = merge(a.las, p, results, os.path.join(out_dir, f"{stem}_v4{ext}"))
    names = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building",
             14: "wire", 15: "tower", 20: "fence", 64: "pole"}
    u, c = np.unique(cls, return_counts=True)
    print(f"\n=== {stem}: done in {(time.time() - t0) / 60:.1f} min ===")
    print("classes: " + "  ".join(f"{names.get(int(v), v)} {100 * n / len(cls):.1f}%" for v, n in zip(u, c)))
    print(f"bit-exact (only the class changed): {'PASS' if ok else 'FAIL'}")
    print(f"LAZ: {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")
    if a.copy_to:
        os.makedirs(a.copy_to, exist_ok=True)
        dst = os.path.join(a.copy_to, os.path.basename(out_path))
        shutil.copy2(out_path, dst)
        for t, path, _ in tiles:
            prev = os.path.join(C.OUT_ROOT, Path(path).stem, "classes_preview.png")
            if os.path.exists(prev):
                shutil.copy2(prev, os.path.join(a.copy_to, f"{Path(path).stem}_preview.png"))
        print(f"copied to {dst}")
    if ok and not a.keep_tiles:
        shutil.rmtree(tdir, ignore_errors=True)   # checkpoint and tiles go only after a good merge


if __name__ == "__main__":
    main()
