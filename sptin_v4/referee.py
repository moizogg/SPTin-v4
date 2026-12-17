"""Building vs vegetation referee.

The building engine and the vegetation engine judge every accepted building independently:
  * building evidence = the candidate's fused building score (roof planes, steps, outline, SPT ...)
  * plant evidence    = the vegetation engine's own fused score on the same points (green, scattering,
                        texture, SPT vegetation, paint ...), computed without knowing the building result

Before this, buildings were decided first and vegetation only saw what was left, so a tree wrongly
accepted as a building never got a second opinion. Now, per accepted building object:
  1. plant evidence clearly stronger than building evidence -> the object is released (its points go
     back to undecided and the vegetation stage decides them like any other object)
  2. both strong (a crown over a roof) -> only the strongly plant-like points are released
  3. otherwise the building stands
Everything the referee does is reported (ctx.reports["referee"]).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.vegetation.veg_engine import is_green

logger = logging.getLogger("sptin_v4")


def referee_buildings(ctx: PipelineContext, cands: pd.DataFrame) -> None:
    R = C.REFEREE
    rep = {"objects": 0, "released_objects": 0, "released_points": 0, "conflict_objects": 0,
           "conflict_points": 0, "decisions": []}
    ctx.reports["referee"] = rep
    vt_all = ctx.feats.get("veg_total")
    acc = ctx.rasters.get("bldg_accepted")
    bf = ctx.rasters.get("bldg_final")
    if not R["enabled"] or vt_all is None or acc is None or bf is None or cands is None or len(cands) == 0:
        return
    lab = ctx.labels
    bpts = np.flatnonzero((lab == C.CLS_BUILDING) & (ctx.hag >= R["min_hag"]))
    if bpts.size == 0:
        return
    # building objects = connected building footprint cells (accepted candidates + their refined rims)
    comp, n = ndimage.label(bf > 0, structure=np.ones((3, 3), int))
    if n == 0:
        return
    compf = comp.ravel()
    cid = compf[ctx.cell[bpts]]
    keep = cid > 0
    bpts, cid = bpts[keep], cid[keep]
    # building evidence per object: best fused total of the accepted candidates inside it
    tot = cands["total"] if "total" in cands else None
    btot = np.full(n + 1, np.nan)
    if tot is not None:
        a = acc.ravel()
        on = a > 0
        pairs = np.unique(np.c_[compf[on], a[on]], axis=0)
        pairs = pairs[pairs[:, 0] > 0]
        tv = tot.reindex(pairs[:, 1]).to_numpy(np.float64)
        for (c_, _), t_ in zip(pairs, tv):
            if np.isfinite(t_):
                btot[c_] = t_ if not np.isfinite(btot[c_]) else max(btot[c_], t_)
    vt = np.nan_to_num(vt_all[bpts].astype(np.float64), nan=0.0)
    green = is_green(ctx)[bpts] if ctx.rgb is not None else np.zeros(bpts.size, bool)
    order = np.argsort(cid, kind="stable")
    sc, sv, sg = cid[order], vt[order], green[order]
    starts = np.searchsorted(sc, np.arange(1, n + 1))
    ends = np.searchsorted(sc, np.arange(1, n + 1), side="right")
    release = np.zeros(ctx.n, bool)
    res2 = ctx.grid.res ** 2
    for k in range(n):
        s, e = starts[k], ends[k]
        if e - s < R["min_points"]:
            continue
        rep["objects"] += 1
        v_med = float(np.median(sv[s:e]))
        g_sh = float(sg[s:e].mean())
        b = float(btot[k + 1]) if np.isfinite(btot[k + 1]) else 0.0
        idx = bpts[order[s:e]]
        if v_med >= R["veg_min"] and v_med >= b + R["margin"]:
            release[idx] = True
            rep["released_objects"] += 1
            rep["released_points"] += int(idx.size)
            why = "released (plant evidence beats building evidence)"
        elif R["conflict_release"] and b >= R["conflict_bld_min"] \
                and (sv[s:e] >= R["point_veg_min"]).mean() >= R["conflict_min_share"]:
            # crown over a roof: release only strongly plant-like points (green when colour exists)
            pv = sv[s:e] >= R["point_veg_min"]
            if ctx.rgb is not None:
                pv &= sg[s:e]
            sel = idx[pv]
            release[sel] = True
            rep["conflict_objects"] += 1
            rep["conflict_points"] += int(sel.size)
            why = f"conflict: {int(sel.size)} plant points released"
        else:
            continue
        if len(rep["decisions"]) < 40:
            P = ctx.xyz[idx]
            rep["decisions"].append({"x": round(float(P[:, 0].mean()), 1), "y": round(float(P[:, 1].mean()), 1),
                                     "area_m2": round(float(np.unique(ctx.cell[idx]).size * res2), 1),
                                     "building_score": round(b, 2), "plant_score": round(v_med, 2),
                                     "green_share": round(g_sh, 2), "decision": why})
    if release.any():
        lab[release] = 0
        # keep the building footprint raster in step for the stages that follow (fences, cars)
        still = np.zeros(ctx.grid.nx * ctx.grid.ny, bool)
        rest = (lab == C.CLS_BUILDING)
        still[ctx.cell[rest]] = True
        gone = np.zeros_like(still)
        gone[ctx.cell[release]] = True
        bff = bf.ravel().copy()
        bff[gone & ~still] = 0
        ctx.rasters["bldg_final"] = bff.reshape(bf.shape)
    logger.info("Referee: %d building objects, %d released (%d pts), %d conflicts (%d pts)", rep["objects"],
                rep["released_objects"], rep["released_points"], rep["conflict_objects"], rep["conflict_points"])
