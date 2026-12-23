"""Shape before colour for the vegetation step (drone data with colour, needs lightgbm).

Right after the buildings are found, the file holds sure examples of both kinds: accepted roofs, and leaf green
points away from them. A LightGBM model learns from shape and height only what separates the two, and every square of
the file is scored by models that never saw it. The score is used in three places:
  * "green" (veg_engine.is_green): a yellow, brown or faintly green point on a building-like surface is not green;
    leaf green on one only when shape is very sure and SPT, proven in the file, agrees (green sheet roofs).
    Every later step that asks for green gets this answer, except the fence step: green things are never fence.
  * trees of any colour: the wide, high parts of a "fence" that are shaped like the file's green trees, and SPT (proven in the file)
    calls plants, are released as trees (fence/thick_objects.py); such points also count as proof of a plant where
    the vegetation step asks an object for some green (sure_plant).
  * the plant vote (veg_engine.compute_veg_scores): shape votes for or against a plant. Against leaf green it does
    not vote: dense crowns and trimmed hedges are smooth in drone data.
No outside data, no labels. Without lightgbm or without enough examples nothing changes.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def learn_shape(ctx: PipelineContext) -> None:
    """Sets feats["_shape_bld"] (0 plant .. 1 building, NaN = not scored) and feats["_not_leaf"] (bool)."""
    K, rep = C.SHAPE_FIRST, {"ran": False}
    ctx.reports["shape_first"] = rep
    if not K["enabled"] or ctx.modality != "uav_photogrammetry" or ctx.rgb is None:
        rep["skipped"] = "off, not drone data or no colour"
        return
    try:
        _learn(ctx, K, rep)
    except Exception as exc:  # noqa: BLE001  (missing lightgbm included)
        rep["skipped"] = f"failed: {exc!r}"
        logger.warning("Shape first: %s", rep["skipped"])


def _learn(ctx: PipelineContext, K: dict, rep: dict) -> None:
    import lightgbm  # noqa: F401
    from sptin_v4 import self_fuser as F
    t0 = time.time()
    xyz = ctx.xyz - ctx.xyz.min(0)
    rgb = ctx.rgb.astype(np.float32)
    rgb = rgb / max(np.percentile(rgb, 99.5), 1) * 255
    hag = F.height_above_ground(xyz, np.where(ctx.is_ground, 2, 0))
    use = np.flatnonzero(~ctx.is_ground & (hag >= F.MIN_H))
    if use.size < 5000:
        rep["skipped"] = "too few raised points"
        return
    inv, cnt = F.voxels(xyz, use)
    mean = lambda v: np.bincount(inv, weights=v[use].astype(np.float64), minlength=len(cnt)) / cnt
    centre = np.column_stack([mean(xyz[:, i]) for i in range(3)])
    X, _, tree = F.shape_features(centre, mean(hag), cnt)
    _, nb = tree.query(centre, k=30, workers=-1)
    r, g, b = (mean(rgb[:, i])[nb].mean(1) for i in range(3))
    green = 2 * g - r - b
    leaf = (green > 15) & (g >= r)
    near = mean(ctx.labels == C.CLS_BUILDING)[nb].mean(1)
    roof, plant = (near > .97) & (green < 8), (near < .03) & leaf
    rep["examples"] = [int(roof.sum()), int(plant.sum())]
    if min(rep["examples"]) < 2000:
        rep["skipped"] = "too few sure roofs or plants to learn from"
        return
    fold, rng = F.squares(centre), np.random.default_rng(1)
    s = F.learn(X, roof, plant, 60, fold, rng)[0][nb].mean(1)     # first round: drop examples that shape contradicts
    p = F.learn(X, roof & (s > .3), plant & (s < .7), 100, fold, rng)[0]
    p = p[nb].mean(1)
    rep["agree_with_examples"] = [round(float((p[roof] > .5).mean()), 4), round(float((p[plant] < .5).mean()), 4)]
    out = np.full(ctx.n, np.nan, np.float32)
    out[use] = p[inv]
    ctx.feats["_shape_bld"] = out
    flag = np.zeros(ctx.n, bool)
    flag[use] = ((p > K["sure"]) & ~leaf)[inv]
    from sptin_v4.vegetation.veg_engine import is_green, spt_tree_trust
    spt_tree_trust(ctx)
    if ctx.reports["spt_tree_trust"]["trusted"]:      # a leaf green roof: only when shape is very sure and SPT agrees
        pb, pv = np.asarray(ctx.probs["dales_building"]), np.asarray(ctx.probs["dales_veg"])
        flag |= (np.nan_to_num(out, nan=0.0) > K["green_roof"]) & (pb > pv)
    rep["no_longer_green"] = int((is_green(ctx) & flag).sum())
    ctx.feats["_not_leaf"] = flag
    lf = np.zeros(ctx.n, bool)
    lf[use] = leaf[inv]
    lf &= ~flag
    ctx.feats["_leaf"] = lf
    ctx.feats.pop("_soft_green", None)
    rep.update(ran=True, seconds=round(time.time() - t0, 1))
    logger.info("Shape first: %s", rep)


def shape_vote(ctx: PipelineContext):
    """Plant vote from shape, or None."""
    p = ctx.feats.get("_shape_bld")
    if p is None:
        return None
    K = C.SHAPE_FIRST
    q = np.clip(p, .02, .98)
    v = np.clip(np.log((1 - q) / q), -K["max_vote"], K["max_vote"])
    return np.where(ctx.feats["_leaf"], np.maximum(v, 0.0), v).astype(np.float32)


def sure_plant(ctx: PipelineContext) -> np.ndarray:
    """Plants of any colour (autumn, red, dry): shape says plant and SPT, proven on this file's trees, agrees."""
    m = ctx.feats.get("_sure_plant")
    if m is not None:
        return m
    from sptin_v4.vegetation.veg_engine import spt_tree_trust
    p, K = ctx.feats.get("_shape_bld"), C.SHAPE_FIRST
    spt_tree_trust(ctx)
    if p is None or not ctx.reports["spt_tree_trust"]["trusted"]:
        m = np.zeros(ctx.n, bool)
    else:
        m = (np.nan_to_num(p, nan=1.0) <= K["plant_shape"]) & (np.asarray(ctx.probs["dales_veg"]) >= K["plant_spt"])
    ctx.feats["_sure_plant"] = m
    return m
