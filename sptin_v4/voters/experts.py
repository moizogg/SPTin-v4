"""DALES SPT and FLAIR voters: read per-point probabilities cached by the deep-learning steps.

The deep models run in their own environments (DALES SPT needs the special SPT env; FLAIR needs
PyTorch), so they write one ``.npy`` per input file, in the input's point order:

* ``<stem>_dales_probs_f16.npy``  shape (N, 8): DALES classes 0 ground, 1 vegetation, 2 cars,
  3 trucks, 4 power lines, 5 fences, 6 poles, 7 buildings (produced by the V3.3 notebook DALES cell).
* ``<stem>_flair_probs_f16.npy``  shape (N, 2): FLAIR building, FLAIR vegetation
  (produced by ``tools/run_flair_cache.py``).

If a file is missing or has the wrong length, that voter abstains.
"""

from __future__ import annotations

import glob
import logging
import os

import numpy as np

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def find_expert_file(ctx: PipelineContext, kind: str, explicit: str | None) -> str | None:
    """Locate ``<stem>_<kind>_probs*.npy`` in the configured cache folders (or an explicit path)."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    stems = dict.fromkeys([ctx.stem, ctx.stem.replace(" ", "_")])   # V3.3 notebooks replace spaces
    names = [f"{st}_{kind}_probs{suf}.npy" for st in stems for suf in ("_f16", "")]
    dirs = list(C.EXPERT_CACHE_DIRS) + [os.path.dirname(ctx.in_path), ctx.out_dir]
    for d in dirs:
        for nm in names:
            p = os.path.join(d, nm)
            if os.path.exists(p):
                return p
    for d in dirs:  # one level of sub-folders (no deep Drive crawl), e.g. /content/work_cache/<stem>/
        for nm in names:
            hits = sorted(glob.glob(os.path.join(d, "*", nm)))
            if hits:
                return hits[0]
    return None


def _load(ctx: PipelineContext, path: str, ncols: int) -> np.ndarray | None:
    if path.lower().endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
    else:   # raw row-major little-endian float16 [N, ncols] (Windows viewer worker)
        nbytes = os.path.getsize(path)
        if nbytes != ctx.n * ncols * 2:
            logger.warning("Raw expert file %s has %d bytes, expected %d: ignored", path, nbytes, ctx.n * ncols * 2)
            return None
        arr = np.memmap(path, dtype="<f2", mode="r", shape=(ctx.n, ncols))
    if arr.ndim != 2 or arr.shape[0] != ctx.n or arr.shape[1] < ncols:
        logger.warning("Expert file %s has shape %s, expected (%d, >=%d): ignored", path, arr.shape, ctx.n, ncols)
        return None
    out = np.empty((ctx.n, arr.shape[1]), dtype=np.float32)
    for s in range(0, ctx.n, C.CHUNK_POINTS):
        e = min(s + C.CHUNK_POINTS, ctx.n)
        out[s:e] = np.asarray(arr[s:e], dtype=np.float32)
    return out


def _mean_raster(ctx: PipelineContext, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return ctx.grid.rasterize(values[mask], ctx.cell[mask], "mean")


def run_dales(ctx: PipelineContext) -> bool:
    """Load cached DALES SPT probabilities into ``ctx.probs`` (dales_ground/veg/building/car/fence)."""
    path = find_expert_file(ctx, "dales", C.DALES_PROBS_PATH)
    if path is None:
        ctx.reports["dales_status"] = "no cached DALES probabilities found"
        logger.warning("DALES voter abstains: %s", ctx.reports["dales_status"])
        return False
    p = _load(ctx, path, 8)
    if p is None:
        ctx.reports["dales_status"] = f"wrong shape: {path}"
        return False
    computed = np.nansum(p, axis=1) > 1e-3        # rows of tiles DALES never processed stay all-zero
    ci = C.DALES_CLASS_INDEX
    def col(*names: str) -> np.ndarray:
        v = np.zeros(ctx.n, dtype=np.float32)
        for nm in names:
            v += np.clip(p[:, ci[nm]], 0.0, 1.0)
        v[~computed] = np.nan
        return v
    ctx.probs["dales_ground"] = col("ground")
    ctx.probs["dales_veg"] = col("veg")
    ctx.probs["dales_building"] = col("building")
    ctx.probs["dales_car"] = col("car", "truck")
    ctx.probs["dales_fence"] = col("fence")
    ctx.probs["dales_struct"] = col("pole", "wire")
    ctx.probs["dales_pole"] = col("pole")
    sel = ctx.hag >= C.CAND_MIN_HAG
    ctx.rasters["dales_building"] = _mean_raster(ctx, ctx.probs["dales_building"], sel)
    ctx.rasters["dales_vehicle"] = _mean_raster(ctx, ctx.probs["dales_car"], sel)
    ctx.reports["dales_status"] = f"ok ({os.path.basename(path)}, {computed.mean():.1%} of points covered)"
    logger.info("DALES voter: %s", ctx.reports["dales_status"])
    return True


def run_flair(ctx: PipelineContext) -> bool:
    """Load cached FLAIR probabilities into ``ctx.probs`` (flair_building, flair_veg) and rasters."""
    path = find_expert_file(ctx, "flair", C.FLAIR_PROBS_PATH)
    if path is None:
        ctx.reports["flair_status"] = "no cached FLAIR probabilities found"
        logger.warning("FLAIR voter abstains: %s", ctx.reports["flair_status"])
        return False
    p = _load(ctx, path, 2)
    if p is None:
        ctx.reports["flair_status"] = f"wrong shape: {path}"
        return False
    ctx.probs["flair_building"] = np.clip(p[:, 0], 0.0, 1.0)
    ctx.probs["flair_veg"] = np.clip(p[:, 1], 0.0, 1.0)
    pt_dsm = ctx.grid.sample(ctx.rasters["dsm"], ctx.cell)
    top = ctx.xyz[:, 2] >= pt_dsm - C.TOP_LAYER_M
    ctx.rasters["flair_building"] = _mean_raster(ctx, ctx.probs["flair_building"], top)
    ctx.rasters["flair_veg"] = _mean_raster(ctx, ctx.probs["flair_veg"], top)
    ctx.reports["flair_status"] = f"ok ({os.path.basename(path)})"
    logger.info("FLAIR voter: %s", ctx.reports["flair_status"])
    return True


def run_deepforest(ctx: PipelineContext) -> bool:
    """Load cached DeepForest crown scores (tools/run_deepforest.py) into ctx.probs["deepforest_tree"]."""
    if not C.DEEPFOREST_ENABLED:
        return False
    path = find_expert_file(ctx, "deepforest", C.DEEPFOREST_PROBS_PATH)
    if path is None:
        ctx.reports["deepforest_status"] = "no cached DeepForest crowns found"
        logger.info("DeepForest voter abstains: %s", ctx.reports["deepforest_status"])
        return False
    p = _load(ctx, path, 1)
    if p is None:
        ctx.reports["deepforest_status"] = f"wrong shape: {path}"
        return False
    ctx.probs["deepforest_tree"] = np.clip(p[:, 0], 0.0, 1.0)
    ctx.reports["deepforest_status"] = f"ok ({os.path.basename(path)}, {np.mean(p[:, 0] > 0):.1%} of points in a crown)"
    logger.info("DeepForest voter: %s", ctx.reports["deepforest_status"])
    return True
