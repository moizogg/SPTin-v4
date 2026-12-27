"""Pictures of the classified results made by dev/wire_check_compare.py (same session, nothing is rerun).

    python dev/class_pictures.py --out <folder> <file.las|laz> [<file2> ...]

Per file one top view (highest point per pixel, thin objects enlarged a little so they stay visible): one
picture when the wire check changed nothing, before / after side by side plus a zoom otherwise.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MPLBACKEND"] = "Agg"
from sptin_v4 import config as C  # noqa: E402

CLASSES = {1: ("unclassified", "#9e9e9e"), 2: ("ground", "#d8c3a0"), 3: ("low vegetation", "#b5dd8b"),
           4: ("medium vegetation", "#5fb04c"), 5: ("high vegetation", "#1d6b2c"), 6: ("building", "#d9483b"),
           14: ("wire", "#0033ff"), 15: ("tower", "#ff00d4"), 17: ("bridge", "#7a00c8"), 20: ("fence / wall", "#f2a900"), 64: ("pole", "#00c2d1")}
THIN = (64, 15, 14)      # drawn last, one pixel wider
MAX_PX = 1500


def _rgb(hex_: str) -> tuple:
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def _render(x, y, order, cls, box, px):
    """Top view of the points in box; ``order`` sorts by height, so the highest point wins its pixel."""
    from scipy.ndimage import binary_dilation, grey_dilation
    x0, y0, x1, y1 = box
    w, h = int(np.ceil((x1 - x0) / px)), int(np.ceil((y1 - y0) / px))
    o = order[(x[order] >= x0) & (x[order] < x1) & (y[order] >= y0) & (y[order] < y1)]
    ix, iy = ((x[o] - x0) / px).astype(int), ((y[o] - y0) / px).astype(int)
    code = np.zeros((h, w), np.uint8)
    code[iy, ix] = cls[o]
    code = np.where(code == 0, grey_dilation(code, size=(3, 3)), code)
    for c in THIN:
        m = cls[o] == c
        if m.any():
            g = np.zeros((h, w), bool)
            g[iy[m], ix[m]] = True
            code[binary_dilation(g, iterations=1)] = c
    img = np.full((h, w, 3), 255, np.uint8)
    for c, (_, col) in CLASSES.items():
        img[code == c] = _rgb(col)
    return img


def picture(path: str, out: str) -> list[str]:
    import laspy
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    stem = Path(path).stem
    work = Path(C.OUT_ROOT) / "wire_check" / stem
    piece = work / f"{stem}.laz"
    las = laspy.read(str(piece if piece.exists() else path))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    before, after = np.load(work / "before.npy"), np.load(work / "after.npy")
    if not (len(x) == before.size == after.size):
        raise SystemExit(f"{stem}: the saved results do not belong to this file")
    order = np.argsort(z, kind="stable")
    x, y = x - x.min(), y - y.min()
    full = (0.0, 0.0, float(x.max()) + 0.01, float(y.max()) + 0.01)
    views = [("", full)]
    ch = np.isin(before, (14, 15)) & (before != after)
    if ch.any():       # zoom on the 60 m square with most changed wire / tower points
        gx, gy = (x[ch] // 20).astype(int), (y[ch] // 20).astype(int)
        cell, n = np.unique(gx * 100000 + gy, return_counts=True)
        cx, cy = cell[n.argmax()] // 100000 * 20 + 10, cell[n.argmax()] % 100000 * 20 + 10
        views.append(("_zoom", (cx - 30.0, cy - 30.0, cx + 30.0, cy + 30.0)))
    done = []
    for tag, box in views:
        side = max(box[2] - box[0], box[3] - box[1])
        # pixel no finer than the point spacing, otherwise the picture is full of holes
        spacing = float(np.sqrt(np.unique((x // 1) * 1e6 + y // 1).size / len(x)))
        px = max(side / MAX_PX, spacing)
        sets = [("before", before), ("after (with wire check)", after)] if ch.any() else [("classified", after)]
        ratio = (box[3] - box[1]) / (box[2] - box[0])
        fig, axs = plt.subplots(1, len(sets), figsize=(9 * len(sets), 9 * ratio + 1.4), squeeze=False)
        shown = set()
        for ax, (name, cls) in zip(axs[0], sets):
            ax.imshow(_render(x, y, order, cls, box, px), origin="lower",
                      extent=(box[0], box[2], box[1], box[3]), interpolation="nearest")
            ax.set_title(name, fontsize=15)
            ax.set_xlabel("metres")
            shown |= set(np.unique(cls).tolist())
        fig.suptitle(stem + (" (zoom)" if tag else ""), fontsize=17)
        fig.legend(handles=[Patch(color=v[1], label=v[0]) for k, v in CLASSES.items() if k in shown],
                   loc="lower center", ncol=5, fontsize=12, frameon=False)
        fig.tight_layout(rect=(0, 0.9 / fig.get_figheight(), 1, 1))
        f = os.path.join(out, f"{stem.replace(' ', '_')}{tag}_picture.png")
        fig.savefig(f, dpi=130)
        plt.close(fig)
        done.append(f)
        print("saved", f, flush=True)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for p in a.files:
        try:
            picture(p, a.out)
        except FileNotFoundError as e:
            print(f"skipped {Path(p).stem}: {e}", flush=True)
