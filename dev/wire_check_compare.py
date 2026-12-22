"""Run one file twice, classifier as it is and with dev/wire_support_check.py, and show what changed.

    python dev/wire_check_compare.py <file.las|laz> --out <folder> [--box x0 y0 x1 y1 --name piece]

Steps: optional cut (box in file coordinates), SPT on the GPU if not cached, run "before", run "after",
then a table of every wire span with its decision and the points that changed class. If anything changed,
both classified LAZ files go to --out; the report JSON always does. A line is printed every 10 seconds.
The classifier code is not modified.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "dev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sptin_v4 import config as C  # noqa: E402

NAMES = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building",
         14: "wire", 15: "tower", 20: "fence", 64: "pole"}
BEAT_S = 10.0


def cut(src: str, dst: str, box) -> None:
    import laspy
    if os.path.exists(dst):
        print(f"piece already cut: {dst}", flush=True)
        return
    x0, y0, x1, y1 = box
    tmp = dst.replace(".laz", "_part.laz")
    kept, seen, t0, nxt = 0, 0, time.time(), time.time() + BEAT_S
    with laspy.open(src) as fh:
        total = fh.header.point_count
        with laspy.open(tmp, mode="w", header=fh.header) as out:
            for pts in fh.chunk_iterator(5_000_000):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                m = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                if m.any():
                    out.write_points(pts[m])
                seen += len(x)
                kept += int(m.sum())
                if time.time() >= nxt:
                    el = time.time() - t0
                    print(f"   cutting: {100 * seen / total:3.0f}% read, {kept:,} points kept, "
                          f"~{el * (total - seen) / seen:.0f} s left", flush=True)
                    nxt = time.time() + BEAT_S
    if not kept:
        os.remove(tmp)
        raise SystemExit(f"no points of {src} fall inside the box {box}")
    os.replace(tmp, dst)
    print(f"cut {kept:,} of {total:,} points -> {dst}", flush=True)


def worker(mode: str, path: str, work: str) -> None:
    import logging

    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.run_v4 import run_pipeline
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if mode == "after":
        import wire_support_check
        wire_support_check.install()
    print("[read] ...", flush=True)
    ctx = read_las(path)
    print("[ground] ...", flush=True)
    run_ground(ctx)
    cls = run_pipeline(ctx)
    np.save(os.path.join(work, f"{mode}.npy"), np.asarray(cls, np.uint8))
    if getattr(ctx, "wire_around", None) is not None:
        np.save(os.path.join(work, "around.npy"), ctx.wire_around)
    keys = ("wires", "towers", "poles", "wire_support", "tower_candidates", "class_share", "dales_status", "dales_ok")
    rep = {k: ctx.reports.get(k) for k in keys}
    rep["modality"] = ctx.modality
    with open(os.path.join(work, f"{mode}.json"), "w") as fh:
        json.dump(rep, fh, default=str)


def run_child(cmd, title: str, log) -> int:
    from tools.classify import run_live
    t0 = time.time()
    st = {"stage": "starting"}
    print(f"\n>> {title}", flush=True)

    def on_line(ln):
        if ln.startswith("[") and ln.endswith("] ..."):
            st["stage"] = ln[1:-5].replace("_", " ")
        elif "Traceback" in ln or "Error" in ln or "abstains" in ln:
            print("   !", ln.strip()[:160], flush=True)

    def label(cpu, ram):
        print(f"   {time.time() - t0:4.0f} s | {st['stage']} | CPU {cpu or 0:.0f}% | RAM {ram:.1f} GB", flush=True)
    rc = run_live(cmd, dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1"), log, label, on_line, BEAT_S)
    print(f"   finished in {time.time() - t0:.0f} s" if rc == 0 else f"   FAILED (exit {rc}), log: {log.name}", flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--out", required=True, help="folder for the report and the classified LAZ files")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--name", default="", help="name of the cut piece")
    ap.add_argument("--spt-python", default="/content/spt_env/bin/python")
    ap.add_argument("--no-spt", action="store_true", help="run without SPT on purpose")
    ap.add_argument("--worker", choices=["before", "after"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.las, a.out)
        return
    if not os.path.exists(a.las):
        raise SystemExit(f"file not found: {a.las}")

    stem = a.name if a.box and a.name else Path(a.las).stem + ("_piece" if a.box else "")
    work = os.path.join(C.OUT_ROOT, "wire_check", stem)
    os.makedirs(work, exist_ok=True)
    print(f"\n===== {stem} =====", flush=True)
    path = a.las
    if a.box:
        path = os.path.join(work, f"{stem}.laz")
        cut(a.las, path, a.box)

    if not a.no_spt:
        import subprocess
        from types import SimpleNamespace

        from sptin_v4.voters.experts import find_expert_file
        look = SimpleNamespace(stem=stem, in_path=path, out_dir=work)
        if not find_expert_file(look, "dales", None):
            subprocess.run([sys.executable, "-m", "tools.classify", path, "--spt", "--spt-only",
                            "--spt-python", a.spt_python], cwd=str(ROOT))
        if not find_expert_file(look, "dales", None):
            raise SystemExit("SPT gave no result, so this would not be the real pipeline: stopped. "
                             "Check that the runtime has a GPU (or add --no-spt).")

    with open(os.path.join(work, "run.log"), "w") as log:
        for mode in ("before", "after"):
            what = "classifier as it is" if mode == "before" else "with the wire check"
            if run_child([sys.executable, os.path.abspath(__file__), path, "--worker", mode, "--out", work],
                         f"{mode}: {what}", log):
                log.flush()
                print("".join(open(log.name).readlines()[-15:]))
                raise SystemExit(1)

    cls = {m: np.load(os.path.join(work, f"{m}.npy")) for m in ("before", "after")}
    rep = {m: json.load(open(os.path.join(work, f"{m}.json"))) for m in ("before", "after")}
    b, f = cls["before"], cls["after"]
    print(f"\n--- result: {stem} ({b.size:,} points, {rep['before']['modality']}, "
          f"SPT voted: {'yes' if rep['before']['dales_ok'] else 'NO'})")
    for c in (14, 15, 64):
        print(f"{NAMES[c]:>6} points: {int((b == c).sum()):>8,} -> {int((f == c).sum()):>8,}")
    for m in ("before", "after"):
        print(f"{m:>6}: {rep[m]['wires'].get('spans', 0)} wire spans, {rep[m]['towers'].get('towers', 0)} towers")
    spans = rep["after"]["wire_support"] or []
    if spans:
        print("every wire span found (surface / roof edge = rejected, wire = kept):")
        for s in sorted(spans, key=lambda s: -s["attached"]):
            print(f"   {s['decision']:>9} | attached {s['attached']:.2f} | building beside {s['building_beside']:.2f} | "
                  f"line-like {s['linearity']:.2f} | SPT wire {'-' if s['spt_wire'] is None else s['spt_wire']} | "
                  f"{s['length_m']:6.1f} m | at {s['x']:.1f}, {s['y']:.1f}")
        print("cross-sections:")
        for s in sorted(spans, key=lambda s: -s["attached"])[:12]:
            print(f" * {s['decision']} at {s['x']:.1f}, {s['y']:.1f}: " + "\n".join(s["profile"]))
    for t in rep["before"]["tower_candidates"] or []:
        if str(t.get("decision", "")).startswith("tower"):
            print("before, tower:", t)
    ch = b != f
    moves = {}
    if ch.any():
        pair, cnt = np.unique(b[ch].astype(int) * 256 + f[ch], return_counts=True)
        moves = {f"{NAMES.get(int(p) // 256, int(p) // 256)} -> {NAMES.get(int(p) % 256, int(p) % 256)}": int(n)
                 for p, n in zip(pair, cnt)}
    print(f"changed points: {int(ch.sum()):,}")
    for k, v in sorted(moves.items(), key=lambda kv: -kv[1]):
        print(f"   {v:>8,}  {k}")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{stem}_wire_check.json"), "w") as fh:
        json.dump({"points": int(b.size), "changed": moves, **rep}, fh, indent=1)
    if ch.any():
        from sptin_v4.io_out import write_classified
        for m in ("before", "after"):
            local = write_classified(path, os.path.join(work, f"{stem}_{m}.{C.OUTPUT_EXT}"), cls[m])
            print("saved", shutil.copy2(local, a.out), flush=True)
    if spans:
        import laspy
        las = laspy.read(path)
        idx = np.load(os.path.join(work, "around.npy"))
        las.points = las.points[idx]
        las.classification = np.where(b[idx] == 64, 1, b[idx])
        small = os.path.join(a.out, f"{stem}_wire_surroundings.laz")
        las.write(small)
        print(f"points around the wires, with the 'before' classes: {small} ({os.path.getsize(small) / 1e6:.1f} MB)")
    if not ch.any():
        print("nothing changed, so no LAZ was saved")
    print(f"report: {a.out}/{stem}_wire_check.json", flush=True)


if __name__ == "__main__":
    main()
