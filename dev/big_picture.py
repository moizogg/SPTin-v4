"""Top view of a big classified cloud, read piece by piece: photo colours and classes, two PNG files.

    python dev/big_picture.py classified.laz --out <folder> [--px 0.25]

The highest point wins its pixel. Pixels get larger where a side would pass 8000. Also prints the class shares.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy.ndimage import grey_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from class_pictures import CLASSES, _rgb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cloud")
    ap.add_argument("--out", required=True)
    ap.add_argument("--px", type=float, default=0.25)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with laspy.open(a.cloud) as f:
        lo, hi, n = f.header.mins, f.header.maxs, f.header.point_count
        px = max(a.px, (hi - lo)[:2].max() / 8000)
        w, h = (int((hi[i] - lo[i]) / px) + 1 for i in (0, 1))
        top, code = np.full(w * h, -np.inf, np.float32), np.zeros(w * h, np.uint8)
        col, share, seen = np.zeros((w * h, 3), np.uint16), np.zeros(256, np.int64), 0
        colour = "red" in f.header.point_format.dimension_names
        for p in f.chunk_iterator(5_000_000):
            c, z = np.asarray(p.classification), (np.asarray(p.z) - lo[2]).astype(np.float32)
            share += np.bincount(c, minlength=256)
            i = ((hi[1] - np.asarray(p.y)) / px).astype(np.int64).clip(0, h - 1) * w + ((np.asarray(p.x) - lo[0]) / px).astype(np.int64).clip(0, w - 1)
            o = np.lexsort((z, i))
            o = o[np.r_[i[o][1:] != i[o][:-1], True]]          # highest point of this piece per pixel
            o = o[z[o] > top[i[o]]]
            top[i[o]], code[i[o]] = z[o], c[o]
            if colour:
                col[i[o]] = np.c_[p.red, p.green, p.blue][o]
            seen += len(c)
            print(f"   picture: {100 * seen / n:3.0f}%", flush=True)
    code = code.reshape(h, w)
    code = np.where(code == 0, grey_dilation(code, size=(3, 3)), code)
    img = np.full((h, w, 3), 255, np.uint8)
    for c, (_, hexa) in CLASSES.items():
        img[code == c] = _rgb(hexa)
    stem = Path(a.cloud).stem
    Image.fromarray(img).save(os.path.join(a.out, f"{stem}_classes.png"))
    if colour:
        full = np.isfinite(top)
        v = np.clip(col / max(np.percentile(col[full][::50], 99.5), 1) * 255, 0, 255).astype(np.uint8)
        v[~full] = 255
        Image.fromarray(v.reshape(h, w, 3)).save(os.path.join(a.out, f"{stem}_photo.png"))
    print(f"{n:,} points, {px:.2f} m per pixel | " + "  ".join(f"{CLASSES.get(c, (c,))[0]} {100 * share[c] / n:.2f}%" for c in np.flatnonzero(share)))


if __name__ == "__main__":
    main()
