"""Experiment: SAM 3 (text-prompted image segmentation) as a building / tree vote for point clouds.

    python -m tools.sam3_test <classified.laz> [--out DIR] [--res 0.15] [--score 0.4]
                              [--prompts building tree]

Input is a v4 output LAZ (same points as the original, with RGB and the v4 classes): the v4 ground
class gives the terrain, and the v4 classes are what SAM 3 is compared against.

Steps
 1. render a top-view orthophoto from the RGB points (highest point per pixel, small holes filled)
 2. cut it into overlapping tiles, run SAM 3 with each text prompt, keep the best score per pixel
 3. project back to the points: a point gets the prompt's score of its pixel, only if it is high
    enough above the terrain (roofs >= 1.0 m, trees >= 0.5 m), so the ground next to a wall is not hit
 4. compare with the v4 classes, save pictures, a LAZ with the SAM-only classes and the per-point
    scores (float16 [N, n_prompts]) for later use as a vote

SAM 3 needs a CUDA GPU and access to the gated checkpoint on Hugging Face (facebook/sam3).
Nothing here changes the classifier; it is a separate test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAG_MIN = {"building": 1.0, "roof": 1.0, "rooftop": 1.0, "house": 1.0, "flat roof": 1.0, "tree": 0.5, "trees": 0.5,
           "vegetation": 0.3, "bush": 0.3}


# ---------------------------------------------------------------- rendering

def render_ortho(xyz: np.ndarray, rgb: np.ndarray, res: float, fill_px: int = 3):
    """Top-most point per pixel -> RGB image (H, W, 3) uint8 (row 0 = north), pixel index per point,
    and the grid origin. Empty pixels within fill_px of a filled one take its colour; others are black."""
    x0, y1 = xyz[:, 0].min(), xyz[:, 1].max()
    col = ((xyz[:, 0] - x0) / res).astype(np.int64)
    row = ((y1 - xyz[:, 1]) / res).astype(np.int64)
    H, W = int(row.max()) + 1, int(col.max()) + 1
    pix = row * W + col
    order = np.lexsort((xyz[:, 2], pix))               # by pixel, then height: last = top point
    last = np.r_[pix[order][1:] != pix[order][:-1], True]
    top = order[last]
    img = np.zeros((H * W, 3), np.uint8)
    have = np.zeros(H * W, bool)
    img[pix[top]] = rgb[top]
    have[pix[top]] = True
    img, have = img.reshape(H, W, 3), have.reshape(H, W)
    if fill_px > 0 and not have.all():
        d, (ri, ci) = ndimage.distance_transform_edt(~have, return_indices=True)
        near = (~have) & (d <= fill_px)
        img[near] = img[ri[near], ci[near]]
    return img, pix, (x0, y1, H, W)


def terrain_hag(xyz: np.ndarray, is_ground: np.ndarray, cell: float = 1.0) -> np.ndarray:
    """Height above the lowest ground point per cell (holes filled from the nearest ground cell)."""
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    ci = ((xyz[:, 0] - x0) / cell).astype(np.int64)
    ri = ((xyz[:, 1] - y0) / cell).astype(np.int64)
    H, W = int(ri.max()) + 1, int(ci.max()) + 1
    dtm = np.full(H * W, np.inf)
    g = np.flatnonzero(is_ground)
    np.minimum.at(dtm, ri[g] * W + ci[g], xyz[g, 2])
    dtm = dtm.reshape(H, W)
    miss = ~np.isfinite(dtm)
    if miss.all():
        return xyz[:, 2] - xyz[:, 2].min()
    if miss.any():
        _, (rr, cc) = ndimage.distance_transform_edt(miss, return_indices=True)
        dtm = dtm[rr, cc]
    return xyz[:, 2] - dtm[ri, ci]


# ---------------------------------------------------------------- SAM 3

class Sam3:
    def __init__(self, conf: float = 0.1):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        model = build_sam3_image_model()
        # the processor drops detections below its own confidence threshold (0.5 by default); aerial top
        # views score lower than everyday photos, so let weaker detections through and filter later
        try:
            self.proc = Sam3Processor(model, confidence_threshold=conf)
        except TypeError:
            self.proc = Sam3Processor(model)
        for attr in ("confidence_threshold", "conf_threshold", "score_threshold"):
            if hasattr(self.proc, attr):
                setattr(self.proc, attr, conf)
                print(f"SAM 3 processor {attr} = {conf}")

    def segment(self, tile: np.ndarray, prompts):
        """-> {prompt: (n, h, w) bool masks, (n,) scores}"""
        import torch
        from PIL import Image
        out = {}
        # SAM 3 keeps parts of the model in bfloat16 (as in Meta's example notebooks): run under autocast
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.proc.set_image(Image.fromarray(tile))
            for p in prompts:
                o = self.proc.set_text_prompt(state=state, prompt=p)
                m = o["masks"]
                s = o["scores"]
                m = (m.detach().float().cpu().numpy() if hasattr(m, "detach") else np.asarray(m, np.float32))
                s = (s.detach().float().cpu().numpy() if hasattr(s, "detach") else np.asarray(s, np.float32))
                m = m.reshape((-1,) + m.shape[-2:]) > 0.5 if m.size else np.zeros((0,) + tile.shape[:2], bool)
                out[p] = (m, s.reshape(-1)[: len(m)])
        return out


def run_tiles(img: np.ndarray, model, prompts, tile: int, overlap: int, log=print):
    """Best score per pixel and prompt over overlapping tiles: dict prompt -> (H, W) float32."""
    H, W, _ = img.shape
    score = {p: np.zeros((H, W), np.float32) for p in prompts}
    step = tile - overlap
    rows = list(range(0, max(H - overlap, 1), step))
    cols = list(range(0, max(W - overlap, 1), step))
    n, t0 = len(rows) * len(cols), time.time()
    k = 0
    for r in rows:
        for c in cols:
            k += 1
            sub = img[r:r + tile, c:c + tile]
            if (sub.sum(axis=2) > 0).mean() < 0.05:
                continue
            res = model.segment(np.ascontiguousarray(sub), prompts)
            for p, (m, s) in res.items():
                h, w = sub.shape[:2]
                for mi, si in zip(m, s):
                    mi = mi[:h, :w]
                    view = score[p][r:r + h, c:c + w]
                    np.maximum(view, np.where(mi, si, 0.0).astype(np.float32), out=view)
            el = time.time() - t0
            log(f"  tile {k}/{n}: " + ", ".join(
                f"{p} {len(res[p][0])}" + (f" (scores {np.round(np.sort(res[p][1])[::-1][:6], 2).tolist()})" if len(res[p][1]) else "")
                for p in prompts)
                + f" | {el:.0f}s, ~{el / k * (n - k):.0f}s left")
    return score


# ---------------------------------------------------------------- compare / report

def compare(cls_v4: np.ndarray, sam_b: np.ndarray, sam_t: np.ndarray) -> dict:
    v4b = cls_v4 == 6
    v4v = np.isin(cls_v4, (3, 4, 5))
    f = lambda a, b: float((a & b).sum() / max(a.sum(), 1))  # noqa: E731
    return {
        "v4_building_points": int(v4b.sum()), "v4_veg_points": int(v4v.sum()),
        "sam_building_points": int(sam_b.sum()), "sam_tree_points": int(sam_t.sum()),
        "v4_building -> SAM building": f(v4b, sam_b), "v4_building -> SAM tree": f(v4b, sam_t),
        "v4_building -> SAM neither": f(v4b, ~sam_b & ~sam_t),
        "v4_veg -> SAM tree": f(v4v, sam_t), "v4_veg -> SAM building": f(v4v, sam_b),
        "SAM building -> v4 building": f(sam_b, v4b), "SAM tree -> v4 veg": f(sam_t, v4v),
    }


def pictures(img, score, prompts, cls_v4, pix, shape, out, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, W = shape
    pal = {1: (1, 0, 1), 2: (0.85, 0.75, 0.6), 3: (0.6, 1, 0.4), 4: (0.2, 0.8, 0.2), 5: (0, 0.45, 0),
           6: (0.9, 0.1, 0.1), 14: (0, 0.2, 1), 15: (0, 0.85, 0.9), 20: (1, 0.8, 0), 64: (1, 0.5, 0)}
    v4img = np.zeros((H * W, 3), np.float32)
    order = np.argsort(pix)
    v4img[pix[order]] = np.array([pal.get(int(c), (0, 0, 0)) for c in range(256)], np.float32)[cls_v4[order]]
    v4img = v4img.reshape(H, W, 3)
    over = img.astype(np.float32) / 255 * 0.55
    colours = [(1, 0.1, 0.1), (0.1, 1, 0.1), (0.2, 0.5, 1), (1, 1, 0)]
    for p, cc in zip(prompts, colours):
        m = score[p] >= thr
        over[m] = over[m] * 0.4 + np.array(cc) * 0.6
    fig, axs = plt.subplots(1, 3, figsize=(30, 10 * H / max(W, 1) + 1))
    axs[0].imshow(img); axs[0].set_title("orthophoto rendered from the points")
    axs[1].imshow(over); axs[1].set_title("SAM 3: " + ", ".join(f"{p}={n}" for p, n in zip(prompts, ["red", "green", "blue", "yellow"])))
    axs[2].imshow(v4img); axs[2].set_title("v4 classes (red building, greens vegetation)")
    for a in axs:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sam3_vs_v4.png"), dpi=60)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("laz")
    ap.add_argument("--out", default="/content/sam3_test")
    ap.add_argument("--res", type=float, default=0.15, help="orthophoto pixel size (m)")
    ap.add_argument("--tile", type=int, default=1008)
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument("--score", type=float, default=0.4, help="min SAM score to count a mask")
    ap.add_argument("--prompts", nargs="+", default=["building", "tree"])
    ap.add_argument("--sam-conf", type=float, default=0.1, help="SAM 3 processor confidence threshold")
    a = ap.parse_args(argv)
    import laspy

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    las = laspy.read(a.laz)
    xyz = np.c_[las.x, las.y, las.z]
    cls = np.asarray(las.classification, np.uint8)
    if not {"red", "green", "blue"}.issubset(set(las.point_format.dimension_names)):
        sys.exit("this file has no RGB colour: SAM 3 needs an image")
    rgb = np.c_[las.red, las.green, las.blue]
    if rgb.max() > 255:
        rgb = rgb >> 8
    rgb = rgb.astype(np.uint8)
    print(f"{len(xyz):,} points | rendering at {a.res} m/pixel")
    img, pix, (x0, y1, H, W) = render_ortho(xyz, rgb, a.res)
    hag = terrain_hag(xyz, cls == 2)
    print(f"orthophoto {W} x {H} px ({W * a.res:.0f} x {H * a.res:.0f} m) | {time.time() - t0:.0f}s")

    print("loading SAM 3 ...")
    model = Sam3(a.sam_conf)
    score = run_tiles(img, model, a.prompts, a.tile, a.overlap)

    flat = {p: score[p].ravel()[pix] for p in a.prompts}
    scores_pts = np.stack([np.where(hag >= HAG_MIN.get(p, 1.0), flat[p], 0.0) for p in a.prompts], 1).astype(np.float16)
    np.save(os.path.join(a.out, "sam3_scores_f16.npy"), scores_pts)
    bp = [i for i, p in enumerate(a.prompts) if p in ("building", "roof", "rooftop", "house", "flat roof")]
    tp = [i for i, p in enumerate(a.prompts) if p in ("tree", "trees", "vegetation", "bush")]
    sam_b = (scores_pts[:, bp].max(1) >= a.score) if bp else np.zeros(len(xyz), bool)
    sam_t = (scores_pts[:, tp].max(1) >= a.score) if tp else np.zeros(len(xyz), bool)
    both = sam_b & sam_t
    pick_b = scores_pts[:, bp].max(1) >= scores_pts[:, tp].max(1) if (bp and tp) else sam_b
    sam_b, sam_t = sam_b & (~both | pick_b), sam_t & (~both | ~pick_b)

    rep = compare(cls, sam_b, sam_t)
    rep.update({"prompts": a.prompts, "score_min": a.score, "res_m": a.res, "seconds": round(time.time() - t0, 1)})
    json.dump(rep, open(os.path.join(a.out, "sam3_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))

    pictures(img, score, a.prompts, cls, pix, (H, W), a.out, a.score)
    out_cls = np.where(cls == 2, 2, 1).astype(np.uint8)
    out_cls[sam_t] = 5
    out_cls[sam_b] = 6
    las.classification = out_cls
    las.write(os.path.join(a.out, os.path.splitext(os.path.basename(a.laz))[0] + "_sam3.laz"))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
