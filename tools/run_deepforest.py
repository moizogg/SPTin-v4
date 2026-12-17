"""DeepForest tree crowns as a per-point vote for the vegetation engine.

    python -m tools.run_deepforest <file.las> [--res 0.10] [--out-dir <cache>/experts]

1. renders a top-view orthophoto from the RGB points (highest point per pixel)
2. runs DeepForest (MIT licence, RetinaNet trained on airborne RGB tree crowns) block by block
3. every point gets the best crown score of the box it falls in (0 = in no crown box)

Writes <out-dir>/<stem>_deepforest_probs_f16.npy, shape (N, 1), same point order as the file; the
classifier picks it up like the SPT cache (vegetation vote "deepforest"). Run it in an environment with
torch + deepforest (Colab: pip install deepforest). Uses the GPU when there is one, else CPU (slower).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]


def load_model():
    from deepforest import main as dfm
    m = dfm.deepforest()
    try:
        m.load_model(model_name="weecology/deepforest-tree", revision="main")
    except Exception:  # noqa: BLE001  (older DeepForest)
        m.use_release()
    try:
        import torch
        if torch.cuda.is_available():
            m.model.to("cuda")
            if hasattr(m, "config") and isinstance(m.config, dict):
                m.config["devices"] = 1
                m.config["accelerator"] = "gpu"
    except Exception:  # noqa: BLE001
        pass
    return m


def predict_block(m, block: np.ndarray, patch: int, overlap: float):
    """DeepForest boxes for one RGB block -> array (k, 5): xmin, ymin, xmax, ymax, score (pixels)."""
    import pandas as pd
    df = None
    for img in (block, block.astype(np.float32)):
        try:
            df = m.predict_tile(image=img, patch_size=patch, patch_overlap=overlap, iou_threshold=0.15)
            break
        except TypeError:
            continue
    if df is None or len(df) == 0:
        return np.zeros((0, 5))
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    return df[["xmin", "ymin", "xmax", "ymax", "score"]].to_numpy(np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--res", type=float, default=0.10, help="orthophoto pixel size, m (DeepForest was trained on ~10 cm imagery)")
    ap.add_argument("--block", type=int, default=4000, help="block size in pixels (progress is reported per block)")
    ap.add_argument("--patch", type=int, default=400)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--preview", default=None, help="optional PNG with the boxes drawn on the orthophoto")
    a = ap.parse_args(argv)
    import laspy
    from tools.ortho import render_ortho

    t0 = time.time()
    if a.out_dir is None:
        from sptin_v4 import config as C
        a.out_dir = os.path.join(C.CACHE_ROOT, "experts")
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.las))[0]
    las = laspy.read(a.las)
    if not {"red", "green", "blue"}.issubset(set(las.point_format.dimension_names)):
        sys.exit("no RGB colour in this file: DeepForest needs an image")
    xyz = np.c_[las.x, las.y, las.z]
    rgb = np.c_[las.red, las.green, las.blue]
    rgb = (rgb >> 8 if rgb.max() > 255 else rgb).astype(np.uint8)
    del las
    img, pix, (x0, y1, H, W) = render_ortho(xyz, rgb, a.res)
    print(f"{len(xyz):,} points | orthophoto {W} x {H} px at {a.res} m | {time.time() - t0:.0f}s", flush=True)

    m = load_model()
    score = np.zeros((H, W), np.float32)
    B, pad = a.block, a.patch // 2
    rows, cols = range(0, H, B), range(0, W, B)
    n, k, t1, nbox = len(rows) * len(cols), 0, time.time(), 0
    for r in rows:
        for c in cols:
            k += 1
            r0, c0 = max(r - pad, 0), max(c - pad, 0)
            blk = img[r0:min(r + B + pad, H), c0:min(c + B + pad, W)]
            if (blk.sum(axis=2) > 0).mean() < 0.02:
                continue
            boxes = predict_block(m, np.ascontiguousarray(blk), a.patch, a.overlap)
            for xa, ya, xb, yb, s in boxes:
                i0, i1 = int(max(ya, 0)) + r0, int(min(yb, blk.shape[0])) + r0
                j0, j1 = int(max(xa, 0)) + c0, int(min(xb, blk.shape[1])) + c0
                v = score[i0:i1, j0:j1]
                np.maximum(v, np.float32(s), out=v)
            nbox += len(boxes)
            el = time.time() - t1
            print(f"  block {k}/{n}: {len(boxes)} crowns | {el:.0f}s, ~{el / k * (n - k):.0f}s left", flush=True)
    per_pt = score.ravel()[pix].astype(np.float16)[:, None]
    out = os.path.join(a.out_dir, f"{stem}_deepforest_probs_f16.npy")
    np.save(out, per_pt)
    print(f"saved {out} | {nbox} crown boxes | points in a crown: {np.mean(per_pt[:, 0] > 0):.1%} | {time.time() - t0:.0f}s")
    if a.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        step = max(1, int(np.ceil(max(H, W) / 3000)))
        im = img[::step, ::step].astype(np.float32) / 255
        sc = score[::step, ::step]
        im[sc > 0.3] = im[sc > 0.3] * 0.5 + np.array([0, 0.5, 0])
        plt.figure(figsize=(16, 16 * H / W))
        plt.imshow(im)
        plt.axis("off")
        plt.title("DeepForest crowns (score > 0.3) in green")
        plt.savefig(a.preview, dpi=80, bbox_inches="tight")
        print("preview:", a.preview)


if __name__ == "__main__":
    main()
