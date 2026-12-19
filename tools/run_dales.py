"""Run the official DALES-pretrained Superpoint Transformer (SPT) on any LAS/LAZ.

Writes ``<stem>_dales_probs_f16.npy`` (N, 8) float16 class probabilities in the
exact point order of the input file, which ``sptin_v4.voters.experts`` reads.
Rows for points that could not be predicted are NaN (the fuser treats NaN as
"abstain").

DALES class order: 0 ground, 1 vegetation, 2 cars, 3 trucks, 4 power lines,
5 fences, 6 poles, 7 buildings.

The model, its preprocessing and its weights are untouched official SPT code
(https://github.com/drprojects/superpoint_transformer, weights
spt-2_dales.ckpt from https://zenodo.org/records/8042712), following the
repo's own tutorial "Using a pretrained model on custom data". Our code only
does: reading the LAS, unit conversion to metres, tiling with an overlap
halo, and mapping the per-superpoint probabilities back to every point.

Runs inside the SPT environment (Python 3.10, torch 2.2, CUDA GPU):

    /content/spt_env/bin/python tools/run_dales.py input.las \
        --spt-dir /content/superpoint_transformer \
        --ckpt /content/drive/MyDrive/sptin_cache/models/spt-2_dales.ckpt \
        --out-dir /content/drive/MyDrive/sptin_cache/experts
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["MPLBACKEND"] = "Agg"   # Colab's notebook backend does not exist in the SPT env

DALES_NAMES = ("ground", "vegetation", "cars", "trucks", "power_lines", "fences", "poles", "buildings")
DALES_COLOURS = np.array(
    [[243, 214, 171], [70, 115, 66], [233, 50, 239], [243, 238, 0],
     [190, 153, 153], [0, 233, 11], [239, 114, 0], [0, 150, 255]], dtype=np.uint8)
NUM_CLASSES = 8
INTENSITY_MAX = 60000.0          # official heuristic in src/datasets/dales.py: clip(0, 60000) / 60000


# --------------------------------------------------------------------------- input
def _unit_factors(header) -> tuple[float, float]:
    """Metres per file unit (xy, z) from the LAS CRS. Assumes metres when unknown."""
    try:
        crs = header.parse_crs()
    except Exception:
        crs = None
    if crs is None:
        print("  CRS: none found, assuming metres")
        return 1.0, 1.0
    horiz = crs.sub_crs_list[0] if crs.is_compound else crs
    if horiz.is_geographic:
        raise SystemExit("Geographic (degree) coordinates are not supported; reproject to a metric CRS first.")
    fxy = float(horiz.axis_info[0].unit_conversion_factor)
    fz = fxy
    if crs.is_compound and len(crs.sub_crs_list) > 1:
        vert = next((s for s in crs.sub_crs_list[1:] if s.is_vertical), crs.sub_crs_list[1])
        if vert.axis_info:
            fz = float(vert.axis_info[0].unit_conversion_factor)
    print(f"  CRS: {horiz.name} | xy factor {fxy:g} m/unit, z factor {fz:g} m/unit")
    return fxy, fz


def read_points(path: str, intensity_mode: str, stretch_p99: float = 0.5):
    import laspy

    kw = {}
    if str(path).lower().endswith(".laz"):
        try:
            if laspy.LazBackend.LazrsParallel.is_available():
                kw = {"laz_backend": laspy.LazBackend.LazrsParallel}
        except Exception:  # noqa: BLE001
            pass
    las = laspy.read(path, **kw)
    fxy, fz = _unit_factors(las.header)
    x = np.asarray(las.x, dtype=np.float64) * fxy
    y = np.asarray(las.y, dtype=np.float64) * fxy
    z = np.asarray(las.z, dtype=np.float64) * fz

    has_int = "intensity" in las.point_format.dimension_names
    raw = np.asarray(las.intensity, dtype=np.float32) if has_int else np.zeros(len(x), np.float32)
    if intensity_mode == "auto":
        # constant intensity (e.g. photogrammetry exports fill 65535 everywhere) carries no information
        informative = has_int and np.any(raw > 0) and float(np.ptp(raw)) > 0
        intensity_mode = "dales" if informative else "zero"
    p = np.percentile(raw, [1, 50, 99]) if len(raw) else np.zeros(3)
    if intensity_mode == "dales":
        inten = np.clip(raw, 0.0, INTENSITY_MAX) / INTENSITY_MAX
    elif intensity_mode == "stretch":     # experimental: put this file's p99 at --stretch-p99
        inten = np.clip(raw / max(float(p[2]), 1e-6) * stretch_p99, 0.0, 1.0)
    else:
        inten = np.zeros(len(x), np.float32)
    q = np.percentile(inten, [50, 99])
    print(f"  intensity: mode={intensity_mode} raw p1/p50/p99 = {p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f}"
          f" -> model input p50/p99 = {q[0]:.3f}/{q[1]:.3f}")
    if intensity_mode == "dales" and q[1] < 0.02:
        print("  NOTE: this file's intensity scale is far below the DALES scale, so the model "
              "effectively sees no intensity. Try --intensity stretch as an A/B test.")
    return x, y, z, inten.astype(np.float32), intensity_mode


# --------------------------------------------------------------------------- tiling
def make_tiles(x: np.ndarray, y: np.ndarray, tile: float | None, halo: float, target_pts: float):
    """Square core tiles over the XY extent; each tile also reads a halo for context."""
    xmin, ymin = float(x.min()), float(y.min())
    area = max((float(x.max()) - xmin) * (float(y.max()) - ymin), 1.0)
    density = len(x) / area
    if tile is None:
        side = math.sqrt(target_pts / max(density, 1e-6))      # side incl. halo
        tile = float(np.clip(side - 2.0 * halo, 40.0, 300.0))
    ix = np.floor((x - xmin) / tile).astype(np.int32)
    iy = np.floor((y - ymin) / tile).astype(np.int32)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    print(f"  density ~{density:.1f} pts/m2 | core tile {tile:.0f} m + halo {halo:.0f} m | grid {nx} x {ny}")
    return xmin, ymin, tile, ix, iy, nx, ny


# --------------------------------------------------------------------------- SPT
class SPTRunner:
    def __init__(self, spt_dir: str, ckpt: str, device: str = "cuda"):
        import torch

        self.torch = torch
        os.chdir(spt_dir)                      # init_config / pyrootutils look for .project-root here
        sys.path.insert(0, spt_dir)
        import hydra
        from src.transforms import NAGRemoveKeys, instantiate_datamodule_transforms
        from src.utils import init_config

        self._patch_ground_plane()
        cfg = init_config(overrides=["experiment=semantic/dales", "datamodule.load_full_res_idx=True"])
        self.cfg = cfg
        self.NAGRemoveKeys = NAGRemoveKeys
        t = instantiate_datamodule_transforms(cfg.datamodule)
        self.pre_transform = t["pre_transform"]
        self.on_device = t["on_device_test_transform"]
        self.point_keys = list(cfg.datamodule.point_load_keys)
        self.segment_keys = list(cfg.datamodule.segment_load_keys)

        model = hydra.utils.instantiate(cfg.model)
        model = model._load_from_checkpoint(ckpt)
        self.model = model.eval().to(device)
        self.device = device

    def _patch_ground_plane(self):
        """SPT's GroundElevation fits one ground plane per tile with GPU RANSAC (1 mm tolerance,
        100 tries). On rough terrain (dunes, slopes) no plane is found, the library returns None and
        SPT crashes ('NoneType' object is not subscriptable). Fallback, used only in that case:
        an ordinary least-squares plane through the same low points SPT already selected."""
        torch = self.torch
        import src.transforms.point as P
        import src.utils.ground as G

        original = G.single_plane_model
        runner = self
        runner.plane_fallbacks = 0

        def single_plane_model(pos, random_state=0, residual_threshold=1e-3):
            try:
                return original(pos, random_state=random_state, residual_threshold=residual_threshold)
            except TypeError:
                runner.plane_fallbacks += 1
                p = pos.double()
                A = torch.stack([p[:, 0], p[:, 1], torch.ones_like(p[:, 0])], dim=1)
                coef = torch.linalg.lstsq(A.cpu(), p[:, 2:3].cpu()).solution.to(pos.device).squeeze(1)

                def predict_elevation(pos_query):
                    q = pos_query.double()
                    plane = q[:, 0] * coef[0] + q[:, 1] * coef[1] + coef[2]
                    return (q[:, 2] - plane).to(pos_query.dtype)

                return predict_elevation

        G.single_plane_model = single_plane_model
        P.single_plane_model = single_plane_model

        # If the caller supplies each point's height above a real ground model (Data.hag, metres;
        # voxel-averaged by GridSampling3D like any float attribute), use it as the elevation
        # feature instead of the one-plane-per-tile estimate. Same scaling as SPT's own code.
        orig_process = P.GroundElevation._process

        def _process(gself, data):
            if getattr(data, "hag", None) is not None and gself.scale > 0:
                data.elevation = data.hag.view(-1, 1).float() / gself.scale
                del data.hag
                return data
            return orig_process(gself, data)

        P.GroundElevation._process = _process

    def predict(self, xyz: np.ndarray, inten: np.ndarray, hag: np.ndarray | None = None) -> np.ndarray:
        """(n, 3) metres + (n,) intensity in [0, 1] -> (n, 8) probabilities, input order."""
        torch = self.torch
        from src.data import Data

        offset = xyz.min(axis=0)
        pos = torch.from_numpy((xyz - offset).astype(np.float32))
        n = pos.shape[0]
        data = Data(
            pos=pos,
            pos_offset=torch.from_numpy(offset.astype(np.float32)),
            intensity=torch.from_numpy(inten),
            y=torch.full((n,), NUM_CLASSES, dtype=torch.long),      # "void" label, like an unlabelled test tile
        )
        if hag is not None:
            data.hag = torch.from_numpy(np.ascontiguousarray(hag, dtype=np.float32))
        with torch.no_grad():
            nag = self.pre_transform(data)
            nag = self.NAGRemoveKeys(level=0, keys=[k for k in nag[0].keys if k not in self.point_keys])(nag)
            nag = self.NAGRemoveKeys(level="1+", keys=[k for k in nag[1].keys if k not in self.segment_keys])(nag)
            nag = nag.cuda()                                                  # as in the official tutorial
            nag = self.on_device(nag)
            out = self.model(nag)
            logits = out.logits[0] if out.multi_stage else out.logits         # level-1 superpoints
            probs_sp = torch.softmax(logits.float(), dim=1)
            vox = probs_sp[nag[0].super_index]                                # level-0 voxels
            raw_to_vox = nag[0].sub.to_super_index()                          # every input point -> voxel
            probs = vox[raw_to_vox].cpu().numpy()
        if probs.shape[0] != n:
            raise RuntimeError(f"full-resolution mapping returned {probs.shape[0]} rows for {n} points")
        return probs


# --------------------------------------------------------------------------- preview
def save_preview(x, y, z, probs, path_png: str, res: float = 0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ok = ~np.isnan(probs[:, 0])
    lab = np.full(len(x), -1, np.int16)
    lab[ok] = np.argmax(probs[ok], axis=1)
    cx = ((x - x.min()) / res).astype(np.int64)
    cy = ((y - y.min()) / res).astype(np.int64)
    W, H = int(cx.max()) + 1, int(cy.max()) + 1
    order = np.argsort(z)                                     # highest point per cell wins (top view)
    img = np.full((H, W, 3), 255, np.uint8)
    l = lab[order]
    c = np.where(l[:, None] >= 0, DALES_COLOURS[np.clip(l, 0, 7)], np.array([255, 0, 0], np.uint8))
    img[cy[order], cx[order]] = c
    img = np.flipud(img)                                      # row 0 = north for display
    fig, ax = plt.subplots(figsize=(12, 12 * H / max(W, 1) + 0.6))
    ax.imshow(img, interpolation="nearest")
    ax.set_axis_off()
    ax.legend(handles=[Patch(color=DALES_COLOURS[i] / 255, label=DALES_NAMES[i]) for i in range(8)]
              + [Patch(color=(1, 0, 0), label="no prediction")], loc="upper left",
              bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.set_title("DALES SPT top view (argmax)")
    fig.savefig(path_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("las")
    home = os.environ.get("SPTIN_HOME", "")
    base = home or "/content"
    cache = os.path.join(home, "cache") if home else "/content/drive/MyDrive/sptin_cache"
    cache = os.environ.get("SPTIN_CACHE", "") or cache
    ap.add_argument("--spt-dir", default=os.path.join(base, "superpoint_transformer"))
    ap.add_argument("--ckpt", default=os.path.join(cache, "models", "spt-2_dales.ckpt"))
    ap.add_argument("--out-dir", default=os.path.join(cache, "experts"))
    ap.add_argument("--tile", type=float, default=None, help="core tile side in metres (default: auto from density)")
    ap.add_argument("--halo", type=float, default=float(os.environ.get("SPTIN_SPT_HALO", 20.0)), help="context margin around each tile, metres")
    ap.add_argument("--target-pts", type=float, default=float(os.environ.get("SPTIN_SPT_TARGET_PTS", 2.0e6)), help="auto tile size aims at this many points per tile incl. halo")
    ap.add_argument("--intensity", choices=["auto", "dales", "stretch", "zero"], default="auto",
                    help="auto = official DALES formula if the file has intensity, else zero")
    ap.add_argument("--stretch-p99", type=float, default=0.5, help="stretch mode: model value given to the file's 99th percentile")
    ap.add_argument("--tag", default="", help="optional suffix for output names, e.g. _stretch, for A/B runs")
    ap.add_argument("--max-tiles", type=int, default=0, help="debug: stop after this many tiles")
    ap.add_argument("--max-split", type=int, default=3, help="on GPU out-of-memory, split a tile in 4 up to this many times")
    ap.add_argument("--pts-per-gb", type=float, default=2.8e5, help="max points read per tile per GB of GPU memory")
    ap.add_argument("--hag", default=None, help="per-point height-above-ground .npy (default: <out-dir>/<stem>_hag_f32.npy if present; 'none' to ignore)")
    ap.add_argument("--resume", action="store_true", help="keep points already predicted in an existing output; run only the rest")
    a = ap.parse_args(argv)

    las_path = os.path.abspath(a.las)
    stem = Path(las_path).stem
    os.makedirs(a.out_dir, exist_ok=True)
    out_npy = os.path.join(a.out_dir, f"{stem}_dales{a.tag}_probs_f16.npy" if a.tag else f"{stem}_dales_probs_f16.npy")
    t0 = time.time()

    print(f"[1/4] reading {las_path}")
    x, y, z, inten, imode = read_points(las_path, a.intensity, a.stretch_p99)
    n = len(x)
    print(f"  {n:,} points")

    hag = None
    hag_path = a.hag or os.path.join(a.out_dir, f"{stem}_hag_f32.npy")
    if a.hag != "none" and os.path.exists(hag_path):
        hag = np.load(hag_path)
        if hag.shape != (n,):
            print(f"  WARNING: {hag_path} has {hag.shape} values for {n} points: ignored")
            hag = None
        else:
            print(f"  height above ground: from {os.path.basename(hag_path)} (our SMRF ground)")
    if hag is None:
        print("  height above ground: SPT's own one-plane-per-tile estimate (run tools/export_hag.py first "
              "for sloping terrain)")
    print("[2/4] loading SPT + DALES weights")
    runner = SPTRunner(a.spt_dir, a.ckpt)

    print("[3/4] predicting tiles")
    xmin, ymin, tile, ix, iy, nx, ny = make_tiles(x, y, a.tile, a.halo, a.target_pts)
    probs = np.full((n, NUM_CLASSES), np.nan, dtype=np.float16)
    if a.resume and os.path.exists(out_npy):
        old = np.load(out_npy)
        if old.shape == probs.shape:
            probs[:] = old
            print(f"  resume: {int((~np.isnan(old[:, 0])).sum()):,} points already predicted, only the rest is run")
    failed, done = [], 0

    # points one tile may read, from GPU memory: a 15 GB T4 handled 4.5 M points, failed at 7.3 M
    try:
        gpu_gb = runner.torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    except Exception:
        gpu_gb = 15.0
    max_read = int(a.pts_per_gb * gpu_gb)
    print(f"  GPU {gpu_gb:.1f} GB -> at most {max_read:,} points read per tile (bigger tiles are split first)")

    def run_box(bx0, bx1, by0, by1, label, depth):
        """Predict the core box [bx0,bx1) x [by0,by1) with a halo; split in 4 if too big or out of memory."""
        nonlocal done
        in_box = (x >= bx0) & (x < bx1) & (y >= by0) & (y < by1)
        core = np.flatnonzero(in_box & np.isnan(probs[:, 0]))
        if core.size == 0:
            return
        sel = np.flatnonzero((x >= bx0 - a.halo) & (x < bx1 + a.halo) & (y >= by0 - a.halo) & (y < by1 + a.halo))

        def split(why):
            print(f"  {label}: {why} with {sel.size:,} points -> splitting in 4")
            mx, my = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
            for q, (qx0, qx1, qy0, qy1) in enumerate(((bx0, mx, by0, my), (mx, bx1, by0, my),
                                                      (bx0, mx, my, by1), (mx, bx1, my, by1))):
                run_box(qx0, qx1, qy0, qy1, f"{label}.{q + 1}", depth + 1)

        if sel.size > max_read and depth < a.max_split + 2:
            split("too big for this GPU")
            return
        ts = time.time()
        err, oom, where = None, False, ""
        try:
            p = runner.predict(np.column_stack([x[sel], y[sel], z[sel]]), inten[sel],
                               None if hag is None else hag[sel])
            keep = in_box[sel]
            probs[sel[keep]] = p[keep].astype(np.float16)
            done += 1
            print(f"  {label}: {int(keep.sum()):,} core / {sel.size:,} read, {time.time() - ts:.1f}s")
            del p
            return
        except Exception as exc:
            # keep only text: the exception's traceback holds the failed tile's GPU tensors alive
            err = repr(exc)
            oom = "out of memory" in err.lower()
            if not oom:
                import traceback
                tb = traceback.extract_tb(exc.__traceback__)
                where = " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tb[-4:][::-1])
            del exc
        # outside the except block: the failed attempt's memory can now actually be released
        import gc
        gc.collect()
        runner.torch.cuda.empty_cache()
        if where:
            print(f"  {label}: {err} at {where}"[:600])
        if (oom and depth < a.max_split) or (not oom and depth < 1):
            split("GPU out of memory" if oom else "error")
        else:                                         # keep going; these points stay NaN (= abstain)
            failed.append({"tile": label, "points": int(core.size), "error": err[:300]})
            print(f"  {label} FAILED: {err}"[:300])

    cells = [(i, j) for i in range(nx) for j in range(ny)]
    for k, (i, j) in enumerate(cells):
        bx0, by0 = xmin + i * tile, ymin + j * tile
        # the last row/column is open-ended so points exactly on the max edge are included
        bx1 = xmin + (i + 1) * tile if i < nx - 1 else np.inf
        by1 = ymin + (j + 1) * tile if j < ny - 1 else np.inf
        if not np.any((ix == i) & (iy == j)):
            continue
        if np.isinf(bx1):
            bx1 = float(x.max()) + 1e-3
        if np.isinf(by1):
            by1 = float(y.max()) + 1e-3
        run_box(bx0, bx1, by0, by1, f"tile {k + 1}/{len(cells)} ({i},{j})", 0)
        if a.max_tiles and done >= a.max_tiles:
            break

    print("[4/4] saving")
    np.save(out_npy, probs)
    ok = ~np.isnan(probs[:, 0])
    lab = np.argmax(np.nan_to_num(probs[ok].astype(np.float32)), axis=1)
    frac = {DALES_NAMES[c]: round(float(np.mean(lab == c)), 4) for c in range(NUM_CLASSES)} if ok.any() else {}
    summary = {
        "input": las_path, "points": n, "predicted_points": int(ok.sum()),
        "intensity_mode": imode, "elevation_source": "our_hag" if hag is not None else "spt_ransac_plane", "tile_m": tile, "halo_m": a.halo,
        "tiles_ok": done, "tiles_failed": failed, "class_fractions": frac,
        "seconds": round(time.time() - t0, 1), "output": out_npy,
        "spt_commit": os.popen(f"git -C {a.spt_dir} rev-parse --short HEAD").read().strip(),
    }
    with open(os.path.join(a.out_dir, f"{stem}_dales{a.tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    png = os.path.join(a.out_dir, f"{stem}_dales{a.tag}_preview.png")
    save_preview(x, y, z, probs.astype(np.float32), png)
    if getattr(runner, "plane_fallbacks", 0):
        print(f"  note: ground-plane RANSAC found no plane in {runner.plane_fallbacks} tile(s); least-squares plane used")
    print(json.dumps({k: summary[k] for k in ("points", "predicted_points", "tiles_ok", "class_fractions", "seconds")}, indent=2))
    if failed:
        print(f"WARNING: {len(failed)} tile(s) failed; first error: {failed[0]['error']}")
    print(f"saved {out_npy}\n      {png}")


if __name__ == "__main__":
    main()
