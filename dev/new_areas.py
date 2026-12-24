"""Pick pieces of a big drone cloud the classifier was not tuned on, run them and draw them large.

    python dev/new_areas.py <big.las|laz> --out <folder> [--size 160] [--used x0 y0 x1 y1] [--only-pick]

The cloud is read twice: once for a rough 2 m map (height, green, grey), once to cut the pieces in one go.
Three kinds of place are picked, away from --used and from each other: most houses, most paved ground, most
trees. Each piece then goes through house_parts_compare.py --fix shape (before = 4.2.4, after = this version), and photo and
classes are drawn in four quarters so that small things can be judged. A line every 10 s.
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
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "dev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["MPLBACKEND"] = "Agg"

from class_pictures import CLASSES, _render  # noqa: E402
from sptin_v4 import config as C  # noqa: E402
from sptin_v4.version import VERSION  # noqa: E402

CELL = 2.0


def chunks(fh, title: str):
    total, seen, t0, nxt = fh.header.point_count, 0, time.time(), time.time() + 10
    for pts in fh.chunk_iterator(5_000_000):
        yield pts
        seen += len(pts)
        if time.time() >= nxt:
            print(f"   {title}: {100 * seen / total:3.0f}%, ~{(time.time() - t0) * (total - seen) / seen:.0f} s left", flush=True)
            nxt = time.time() + 10


def rough_map(src: str):
    import laspy
    with laspy.open(src) as fh:
        h = fh.header
        x0, y0 = h.mins[:2]
        W, H = int((h.maxs[0] - x0) / CELL) + 1, int((h.maxs[1] - y0) / CELL) + 1
        n, green, grey = np.zeros(W * H), np.zeros(W * H), np.zeros(W * H)
        lo, hi = np.full(W * H, np.inf), np.full(W * H, -np.inf)
        for p in chunks(fh, "looking at the whole cloud"):
            c = ((np.asarray(p.y) - y0) / CELL).astype(np.int64) * W + ((np.asarray(p.x) - x0) / CELL).astype(np.int64)
            z = np.asarray(p.z)
            r, g, b = (np.asarray(v, np.float32) for v in (p.red, p.green, p.blue))
            s = np.maximum(r + g + b, 1)
            n += np.bincount(c, minlength=W * H)
            green += np.bincount(c, weights=(3 * g / s - 1) > 0.08, minlength=W * H)
            grey += np.bincount(c, weights=(np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) / s < 0.05,
                                minlength=W * H)
            np.minimum.at(lo, c, z)
            np.maximum.at(hi, c, z)
    sh = (H, W)
    has = (n > 0).reshape(sh)
    iy, ix = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
    ground = ndimage.grey_opening(lo.reshape(sh)[iy, ix], size=(13, 13))
    up = has & (np.where(has, hi.reshape(sh), 0) - ground > 3.5)
    k = np.maximum(n, 1)
    is_green = (green / k > 0.4).reshape(sh)
    return x0, y0, {"cover": has, "houses": up & ~is_green, "trees": up & is_green,
                    "paved": has & ~up & (grey / k > 0.6).reshape(sh)}


def pick(x0: float, y0: float, maps: dict, size: float, used) -> list:
    k = int(size / CELL)
    H, W = maps["cover"].shape
    if H < k or W < k:
        raise SystemExit("the cloud is smaller than one piece")
    integ = {q: np.pad(np.cumsum(np.cumsum(m, 0), 1), ((1, 0), (1, 0))) for q, m in maps.items()}
    step = max(1, k // 8)
    rows, cols = np.mgrid[0:H - k + 1:step, 0:W - k + 1:step].reshape(2, -1)
    share = {q: (i[rows + k, cols + k] - i[rows, cols + k] - i[rows + k, cols] + i[rows, cols]) / k ** 2 for q, i in integ.items()}
    free = share["cover"] >= 0.9
    taken = [used] if used else []
    out = []
    bx, by = x0 + cols * CELL, y0 + rows * CELL
    for kind in ("houses", "paved", "trees"):
        ok = free.copy()
        for t in taken:
            ok &= (bx + size <= t[0]) | (bx >= t[2]) | (by + size <= t[1]) | (by >= t[3])
        if not ok.any():
            print(f"no free place left for '{kind}'", flush=True)
            continue
        i = int(np.argmax(np.where(ok, share[kind], -1)))
        box = [float(bx[i]), float(by[i]), float(bx[i] + size), float(by[i] + size)]
        taken.append(box)
        out.append({"name": f"area_{kind}", "box": box, "shares": {q: round(float(s[i]), 2) for q, s in share.items()}})
    return out


def cut_all(src: str, areas: list, folder: str) -> None:
    import laspy
    with laspy.open(src) as fh:
        outs = []
        for a in areas:
            a["file"] = os.path.join(folder, a["name"] + ".laz")
            outs.append(laspy.open(a["file"], mode="w", header=fh.header))
        for p in chunks(fh, "cutting"):
            x, y = np.asarray(p.x), np.asarray(p.y)
            for a, o in zip(areas, outs):
                b = a["box"]
                m = (x >= b[0]) & (x < b[2]) & (y >= b[1]) & (y < b[3])
                if m.any():
                    o.write_points(p[m])
        for o in outs:
            o.close()


def quarters(path: str, cls: np.ndarray, name: str, out: str) -> None:
    import laspy
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    las = laspy.read(path)
    x, y = np.asarray(las.x), np.asarray(las.y)
    x, y = x - x.min(), y - y.min()
    order = np.argsort(np.asarray(las.z), kind="stable")
    rgb = np.c_[las.red, las.green, las.blue].astype(np.float32)
    rgb = np.clip(rgb / max(np.percentile(rgb[::50], 99.5), 1) * 255, 0, 255).astype(np.uint8)
    mx, my = x.max() + .01, y.max() + .01
    for q in range(4):
        i, j = q % 2, q // 2
        b = (i * mx / 2, j * my / 2, (i + 1) * mx / 2, (j + 1) * my / 2)
        px = max(max(b[2] - b[0], b[3] - b[1]) / 1200, float(np.sqrt(mx * my / len(x))))
        img = _render(x, y, order, cls, b, px)
        photo = np.full(img.shape, 255, np.uint8)
        o = order[(x[order] >= b[0]) & (x[order] < b[2]) & (y[order] >= b[1]) & (y[order] < b[3])]
        photo[((y[o] - b[1]) / px).astype(int), ((x[o] - b[0]) / px).astype(int)] = rgb[o]
        fig, axs = plt.subplots(1, 2, figsize=(22, 12))
        for ax, im, t in zip(axs, (photo, img), ("photo colours", VERSION)):
            ax.imshow(im, origin="lower", extent=(b[0], b[2], b[1], b[3]), interpolation="nearest")
            ax.set_title(f"{name}: {t}", fontsize=15)
        fig.legend(handles=[Patch(color=v[1], label=v[0]) for k, v in CLASSES.items() if k in set(np.unique(cls))],
                   loc="lower center", ncol=6, fontsize=12, frameon=False)
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.savefig(os.path.join(out, f"{name}_quarter{q + 1}.png"), dpi=100)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=float, default=160.0)
    ap.add_argument("--used", type=float, nargs=4)
    ap.add_argument("--only-pick", action="store_true")
    ap.add_argument("--no-spt", action="store_true")
    a = ap.parse_args()
    import lightgbm  # noqa: F401  (stop now and not after the first long run)
    os.makedirs(a.out, exist_ok=True)
    folder = os.path.join(C.OUT_ROOT, "new_areas")
    os.makedirs(folder, exist_ok=True)
    areas = pick(*rough_map(a.file), a.size, a.used)
    for r in areas:
        print(f"picked {r['name']}: x {r['box'][0]:.0f}, y {r['box'][1]:.0f}, {a.size:.0f} m | {r['shares']}", flush=True)
    json.dump(areas, open(os.path.join(a.out, "areas.json"), "w"), indent=1)
    if a.only_pick or not areas:
        return
    cut_all(a.file, areas, folder)
    for i, r in enumerate(areas, 1):
        print(f"\n########## piece {i} of {len(areas)}: {r['name']} ##########", flush=True)
        cmd = [sys.executable, str(ROOT / "dev/house_parts_compare.py"), "--fix", "shape", r["file"], "--out", a.out]
        code = subprocess.run(cmd + (["--no-spt"] if a.no_spt else []), cwd=str(ROOT)).returncode
        res = os.path.join(C.OUT_ROOT, "house_parts", r["name"], "after.npy")
        if code or not os.path.exists(res):
            print(f"{r['name']} FAILED (exit {code}), going on with the next piece", flush=True)
            continue
        quarters(r["file"], np.load(res), r["name"], a.out)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
