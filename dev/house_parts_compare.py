"""Run files twice, house-part fix off and on, and show what changed next to the real photo colours.

    python dev/house_parts_compare.py --out <folder> <file.las|laz> [...] [--box x0 y0 x1 y1 --name piece] [--no-spt]

Fix = wall skins on all drone data (PHASE5 skin_all_drone) + house parts SPT recognises (HOUSE_PARTS).
Per file: class counts, which points changed and what SPT / colour say about them, pictures and a report
JSON in --out. The two runs of a file go side by side when there is enough memory. A line every 10 s.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "dev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["MPLBACKEND"] = "Agg"

from class_pictures import CLASSES, _render  # noqa: E402
from sptin_v4 import config as C  # noqa: E402
from wire_check_compare import NAMES, cut  # noqa: E402

ZOOM_M = 40.0
GB_PER_MPTS = 1.0        # memory one run needs per million points (generous)


def worker(mode: str, path: str, work: str) -> None:
    import logging

    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.run_v4 import run_pipeline
    from sptin_v4.vegetation.veg_engine import is_green
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    C.WRITE_DEBUG_PNGS = False
    if os.environ.get("COMPARE_FIX") == "flat":
        C.FLAT_ROOFS["enabled"] = mode == "after"
    elif os.environ.get("COMPARE_FIX") == "cars":
        C.CARS["enabled"] = mode == "after"
    elif os.environ.get("COMPARE_FIX") == "flat+cars":
        C.FLAT_ROOFS["enabled"] = C.CARS["enabled"] = mode == "after"
    elif os.environ.get("COMPARE_FIX") == "plants":
        C.PLANT_PROOF["enabled"] = mode == "after"
    elif os.environ.get("COMPARE_FIX") == "all":
        C.FLAT_ROOFS["enabled"] = C.CARS["enabled"] = C.PLANT_PROOF["enabled"] = mode == "after"
    elif os.environ.get("COMPARE_FIX") == "hills":          # everything new in 4.2.4
        for step in (C.STEEP_GROUND, C.THICK_NOT_FENCE, C.GREY_BLOCKS, C.SELF_FUSER):
            step["enabled"] = mode == "after"
        if mode == "before":
            C.WIRE_NO_SIGN_MAX_SPT = -1.0
    elif os.environ.get("COMPARE_FIX") == "shape":          # everything new in 4.2.5 and 4.3.0
        if mode == "before":
            from sptin_v4 import self_fuser
            self_fuser.COLOUR_FROM_SHAPE = False
            C.SHAPE_FIRST["enabled"] = C.SLOPE_ROOFS["enabled"] = C.BUILDING_MODEL["enabled"] = False
            C.SPT_TRUST.update(min_scatter=-1.0, min_rough=-1.0)
    else:
        C.PHASE5["skin_all_drone"] = C.HOUSE_PARTS["enabled"] = mode == "after"
    ctx = read_las(path)
    run_ground(ctx)
    cls = run_pipeline(ctx)
    np.save(f"{work}/{mode}.npy", np.asarray(cls, np.uint8))
    if mode == "after":
        pb, pv = ctx.probs.get("dales_building"), ctx.probs.get("dales_veg")
        # 0 no SPT, 1 leans building, 2 leans vegetation, 3 something else
        spt = np.zeros(ctx.n, np.uint8) if pb is None else np.where(
            np.maximum(pb, pv) < C.SPT_TRUST["bld_min"], 3, np.where(pb > pv, 1, 2)).astype(np.uint8)
        np.savez(f"{work}/about.npz", spt=spt, green=is_green(ctx), hag=np.nan_to_num(ctx.hag).astype(np.float32))
    keys = ("see_through_frac", "phase5", "spt_tree_trust", "house_parts", "flat_roofs", "parked_cars", "plant_proof", "steep_ground", "thick_not_fence", "grey_blocks", "shape_first", "slope_roofs", "self_fuser", "building_model", "n_candidates", "n_buildings", "wires",
            "towers", "poles", "crown_check", "referee", "dales_status")
    rep = {k: ctx.reports.get(k) for k in keys}
    rep["modality"] = ctx.modality
    json.dump(rep, open(f"{work}/{mode}.json", "w"), default=str)


def run_both(path: str, work: str, n: int) -> None:
    free = int(next(ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")).split()[1]) / 1e6
    together = free > 2 * GB_PER_MPTS * n / 1e6 + 2
    groups = [("before", "after")] if together else [("before",), ("after",)]
    print(f"{n:,} points, {free:.0f} GB memory free: runs go {'side by side' if together else 'one after the other'}", flush=True)
    for grp in groups:
        t0, procs = time.time(), {}
        for m in grp:
            log = open(f"{work}/{m}.log", "w")
            procs[m] = subprocess.Popen([sys.executable, os.path.abspath(__file__), path, "--worker", m, "--out", work],
                                        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        while any(p.poll() is None for p in procs.values()):
            t1 = time.time()
            while time.time() - t1 < 10 and any(p.poll() is None for p in procs.values()):
                time.sleep(0.5)
            st = []
            for m in grp:
                stage = [ln for ln in open(f"{work}/{m}.log", errors="replace") if ln.strip()][-1:] or ["starting"]
                st.append(f"{m}: {'done' if procs[m].poll() == 0 else stage[0].strip()[:60]}")
            print(f"   {time.time() - t0:4.0f} s | " + " | ".join(st), flush=True)
        for m, p in procs.items():
            if p.returncode:
                print("".join(open(f"{work}/{m}.log", errors="replace").readlines()[-15:]))
                raise SystemExit(f"{m} run failed (exit {p.returncode})")


def pictures(las, before, after, stem: str, out: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    x, y = x - x.min(), y - y.min()
    order = np.argsort(z, kind="stable")
    photo = None
    if "red" in las.point_format.dimension_names:
        photo = np.c_[las.red, las.green, las.blue].astype(np.float32)
        photo = np.clip(photo / max(np.percentile(photo[::50], 99.5), 1) * 255, 0, 255).astype(np.uint8)
    spacing = float(np.sqrt(np.unique((x // 1) * 1e6 + y // 1).size / len(x)))
    views = [("", (0.0, 0.0, float(x.max()) + .01, float(y.max()) + .01))]
    ch = before != after
    left = ch.copy()
    for k in range(3):       # the three 40 m squares with most changed points
        if left.sum() < 200:
            break
        key, cnt = np.unique((x[left] // 10).astype(int) * 100000 + (y[left] // 10).astype(int), return_counts=True)
        cx, cy = key[cnt.argmax()] // 100000 * 10 + 5, key[cnt.argmax()] % 100000 * 10 + 5
        b = (cx - ZOOM_M / 2, cy - ZOOM_M / 2, cx + ZOOM_M / 2, cy + ZOOM_M / 2)
        views.append((f"_zoom{k + 1}", b))
        left &= ~((x >= b[0]) & (x < b[2]) & (y >= b[1]) & (y < b[3]))
    for tag, box in views:
        px = max(max(box[2] - box[0], box[3] - box[1]) / 1200, spacing)
        sets = [("before", _render(x, y, order, before, box, px)), ("after", _render(x, y, order, after, box, px))]
        if photo is not None:
            o = order[(x[order] >= box[0]) & (x[order] < box[2]) & (y[order] >= box[1]) & (y[order] < box[3])]
            img = np.full(sets[0][1].shape, 255, np.uint8)
            img[((y[o] - box[1]) / px).astype(int), ((x[o] - box[0]) / px).astype(int)] = photo[o]
            sets.insert(0, ("photo colours", img))
        fig, axs = plt.subplots(1, len(sets), figsize=(8 * len(sets), 8 * (box[3] - box[1]) / (box[2] - box[0]) + 1.4),
                                squeeze=False)
        for ax, (name, img) in zip(axs[0], sets):
            ax.imshow(img, origin="lower", extent=(box[0], box[2], box[1], box[3]), interpolation="nearest")
            ax.set_title(name, fontsize=15)
        shown = set(np.unique(before)) | set(np.unique(after))
        fig.legend(handles=[Patch(color=v[1], label=v[0]) for k, v in CLASSES.items() if k in shown],
                   loc="lower center", ncol=5, fontsize=12, frameon=False)
        fig.tight_layout(rect=(0, 0.9 / fig.get_figheight(), 1, 1))
        f = os.path.join(out, f"{stem.replace(' ', '_')}{tag}_houses.png")
        fig.savefig(f, dpi=110)
        plt.close(fig)
        print("saved", f, flush=True)


def one(path: str, a) -> None:
    import laspy
    stem = a.name if a.box and a.name else Path(path).stem
    work = os.path.join(C.OUT_ROOT, "house_parts", stem)
    os.makedirs(work, exist_ok=True)
    print(f"\n===== {stem} =====", flush=True)
    if a.box:
        dst = os.path.join(C.OUT_ROOT, "wire_check", stem, f"{stem}.laz")    # same piece, cut by wire_check_compare.py
        if not os.path.exists(dst):
            dst = os.path.join(work, f"{stem}.laz")
        cut(path, dst, a.box)
        path = dst
    if not a.no_spt:
        from types import SimpleNamespace

        from sptin_v4.voters.experts import find_expert_file
        look = SimpleNamespace(stem=stem, in_path=path, out_dir=work)
        if not find_expert_file(look, "dales", None):
            subprocess.run([sys.executable, "-m", "tools.classify", path, "--spt", "--spt-only",
                            "--spt-python", a.spt_python], cwd=str(ROOT))
        if not find_expert_file(look, "dales", None):
            raise SystemExit("SPT gave no result: stopped. Check that the runtime has a GPU (or add --no-spt).")
    with laspy.open(path) as fh:
        n = fh.header.point_count
    run_both(path, work, n)
    b, f = np.load(f"{work}/before.npy"), np.load(f"{work}/after.npy")
    q = np.load(f"{work}/about.npz")
    rep = {m: json.load(open(f"{work}/{m}.json")) for m in ("before", "after")}
    ch = b != f
    print(f"\n--- {stem}: {n:,} points, {rep['after']['modality']}, SPT: {rep['after']['dales_status']}")
    print(f"see-through {rep['after']['see_through_frac']} (limit {C.SEE_THROUGH_MIN}) | SPT on trees {rep['after']['spt_tree_trust']}")
    print(f"wall skins: {(rep['before']['phase5'] or {}).get('skin')} -> {(rep['after']['phase5'] or {}).get('skin')} points | "
          f"house parts: {rep['after']['house_parts']} | flat roofs: {rep['after']['flat_roofs']}")
    print(f"parked cars: {rep['after']['parked_cars']}")
    print(f"plant proof: {rep['after']['plant_proof']}")
    print(f"{'class':>14} {'before':>11} {'after':>11}")
    for c in sorted(set(np.unique(b)) | set(np.unique(f))):
        print(f"{NAMES.get(int(c), c):>14} {int((b == c).sum()):>11,} {int((f == c).sum()):>11,}")

    def about(m):
        k = max(int(m.sum()), 1)
        s = q["spt"][m]
        return (f"SPT leans building {(s == 1).sum() / k:.0%}, vegetation {(s == 2).sum() / k:.0%}, other {(s == 3).sum() / k:.0%}"
                f" | green {q['green'][m].mean() if m.any() else 0:.0%} | median height {np.median(q['hag'][m]) if m.any() else 0:.1f} m")
    moves = {}
    print(f"changed points: {int(ch.sum()):,}")
    if ch.any():
        pair, cnt = np.unique(b[ch].astype(int) * 256 + f[ch], return_counts=True)
        for p_, c_ in sorted(zip(pair, cnt), key=lambda t: -t[1]):
            name = f"{NAMES.get(p_ // 256)} -> {NAMES.get(p_ % 256)}"
            moves[name] = int(c_)
            print(f"   {c_:>9,}  {name:<28} {about((b == p_ // 256) & (f == p_ % 256))}")
    left = np.isin(f, (1, 3, 4, 5)) & (q["spt"] == 1) & ~q["green"] & (q["hag"] >= 0.5)
    print(f"still not building although SPT leans building and not green: {int(left.sum()):,} "
          f"(was {int((np.isin(b, (1, 3, 4, 5)) & (q['spt'] == 1) & ~q['green'] & (q['hag'] >= 0.5)).sum()):,}), "
          f"median height {np.median(q['hag'][left]) if left.any() else 0:.1f} m", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"points": n, "changed": moves, **rep}, open(os.path.join(a.out, f"{stem}_houses.json"), "w"), indent=1)
    if ch.any():
        pictures(laspy.read(path), b, f, stem, a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", type=float, nargs=4)
    ap.add_argument("--name", default="")
    ap.add_argument("--spt-python", default="/content/spt_env/bin/python")
    ap.add_argument("--no-spt", action="store_true")
    ap.add_argument("--worker", choices=["before", "after"], help=argparse.SUPPRESS)
    ap.add_argument("--fix", choices=["parts", "flat", "cars", "flat+cars", "plants", "all", "hills", "shape"], default="parts", help="which fix is switched off and on")
    a = ap.parse_args()
    if not a.worker:
        os.environ["COMPARE_FIX"] = a.fix
    if a.worker:
        worker(a.worker, a.files[0], a.out)
    else:
        if a.box and len(a.files) > 1:
            raise SystemExit("--box works with one file")
        for p in a.files:
            if os.path.exists(p):
                one(p, a)
            else:
                print(f"file not found, skipped: {p}", flush=True)
