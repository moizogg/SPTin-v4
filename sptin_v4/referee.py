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
           "conflict_points": 0, "region_patches": 0, "region_points": 0, "shape_patches": 0, "shape_points": 0,
           "decisions": []}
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
    from sptin_v4.vegetation.veg_engine import spt_sure_building
    from sptin_v4.building.grey_blocks import in_grey_block
    sure_bld = spt_sure_building(ctx) | in_grey_block(ctx)          # SPT proven on trees in this file and sure it is roof
    rep["spt_tree_trust"] = ctx.reports.get("spt_tree_trust")
    # 4) large leafy patches inside building objects (a crown merged with a roof): connected cells whose
    #    building points are clearly plant on average (and green when colour exists), at least
    #    region_min_m2 big. Small scattered plant-like spots (mossy roof cells) stay roof.
    if R.get("region_release", False):
        rest = np.flatnonzero((lab == C.CLS_BUILDING) & ~release & (ctx.hag >= R["min_hag"]) & ~sure_bld)
        if rest.size:
            ncell = ctx.grid.nx * ctx.grid.ny
            cr = ctx.cell[rest]
            cnt = np.bincount(cr, minlength=ncell).astype(np.float64)
            vmean = np.bincount(cr, weights=np.nan_to_num(vt_all[rest].astype(np.float64), nan=0.0),
                                minlength=ncell) / np.maximum(cnt, 1)
            plant_cell = (cnt > 0) & (vmean >= R["region_veg_min"])
            if ctx.rgb is not None:
                gmean = np.bincount(cr, weights=is_green(ctx)[rest].astype(np.float64), minlength=ncell) / np.maximum(cnt, 1)
                plant_cell &= gmean >= R["region_min_green"]
            pc2 = plant_cell.reshape(bf.shape)
            k_open = max(1, int(round(R["region_open_m"] / ctx.grid.res)))
            # thin strips (roof edges, walls) are not patches: open with ~1 m before measuring area
            pc2 = ndimage.binary_opening(pc2, structure=np.ones((2 * k_open + 1,) * 2, bool))
            plab, npl = ndimage.label(pc2, structure=np.ones((3, 3), int))
            if npl:
                area = np.bincount(plab.ravel(), minlength=npl + 1) * res2
                big = area >= R["region_min_m2"]
                big[0] = False
                sel_cells = big[plab.ravel()]
                hit = rest[sel_cells[cr]]
                release[hit] = True
                # the referee has decided these are plants: the vegetation stage must not send them to
                # class 1 for failing the colour test (that is exactly why they were roofs before)
                forced = ctx.feats.get("referee_plant")
                if forced is None:
                    forced = np.zeros(ctx.n, bool)
                forced[hit] = True
                ctx.feats["referee_plant"] = forced
                rep["region_patches"] = int(big.sum())
                rep["region_points"] = int(hit.size)
                for r_id in np.flatnonzero(big)[:20]:
                    cc = np.flatnonzero(plab.ravel() == r_id)
                    yy, xx = np.divmod(cc, bf.shape[1])
                    rep["decisions"].append({"x": round(float(ctx.grid.x0 + (xx.mean() + 0.5) * ctx.grid.res), 1),
                                             "y": round(float(ctx.grid.y0 + (yy.mean() + 0.5) * ctx.grid.res), 1),
                                             "area_m2": round(float(area[r_id]), 1),
                                             "decision": "leafy patch inside a building released"})
    # 5) crowns of any colour merged into buildings (red / flowering / dusty trees fail every colour test
    #    and SPT calls them roof): a rounded, rough skin. Per cell: building points scattered (not one
    #    facet) and rough; smoothed over ~1.5 m; patches >= region_min_m2 whose surface is tilted like a
    #    dome (median |nz| <= region_max_nz; rooftop equipment is mostly flat on top: ~0.95).
    #    Measured on Multan: crowns scattering 0.02-0.03, nz 0.77-0.86; roofs 0.003-0.005, nz ~0.99.
    if R.get("region_shape", False):
        rest = np.flatnonzero((lab == C.CLS_BUILDING) & ~release & (ctx.hag >= R["min_hag"]) & ~sure_bld)
        if rest.size:
            ncell = ctx.grid.nx * ctx.grid.ny
            cr = ctx.cell[rest]
            cnt = np.bincount(cr, minlength=ncell).astype(np.float64)
            f = ctx.feats

            def cmean(v):
                return np.bincount(cr, weights=np.nan_to_num(v[rest].astype(np.float64), nan=0.0),
                                   minlength=ncell) / np.maximum(cnt, 1)
            curved = ((cnt >= R["region_min_pts_cell"]) & (cmean(f["scattering"]) >= R["region_scat_min"])
                      & (cmean(f["rough"]) >= R["region_rough_min"])).reshape(bf.shape)
            has = (cnt > 0).reshape(bf.shape)
            w = max(3, int(round(R["region_smooth_m"] / ctx.grid.res)) | 1)
            frac = ndimage.uniform_filter(curved.astype(np.float32), w) / np.maximum(
                ndimage.uniform_filter(has.astype(np.float32), w), 1e-6)
            pc = ndimage.binary_opening((frac >= 0.5) & has, structure=np.ones((3, 3), bool))
            plab, npl = ndimage.label(pc, structure=np.ones((3, 3), int))
            if npl:
                nzc = cmean(np.abs(f["nz"]))
                area = np.bincount(plab.ravel(), minlength=npl + 1) * res2
                flat_l = plab.ravel()
                inside = flat_l > 0
                order_ = np.argsort(flat_l[inside], kind="stable")
                cells_in = np.flatnonzero(inside)[order_]
                bnd_ = np.searchsorted(flat_l[cells_in], np.arange(1, npl + 2))
                ok = np.zeros(npl + 1, bool)
                for r_id in range(1, npl + 1):
                    if area[r_id] < R["region_min_m2"]:
                        continue
                    cc = cells_in[bnd_[r_id - 1]:bnd_[r_id]]
                    cc = cc[cnt[cc] > 0]
                    if cc.size and float(np.median(nzc[cc])) <= R["region_max_nz"]:
                        ok[r_id] = True
                        if len(rep["decisions"]) < 60:
                            yy, xx = np.divmod(cc, bf.shape[1])
                            rep["decisions"].append({
                                "x": round(float(ctx.grid.x0 + (xx.mean() + 0.5) * ctx.grid.res), 1),
                                "y": round(float(ctx.grid.y0 + (yy.mean() + 0.5) * ctx.grid.res), 1),
                                "area_m2": round(float(area[r_id]), 1), "nz": round(float(np.median(nzc[cc])), 2),
                                "decision": "crown-shaped patch inside a building released"})
                hit = rest[ok[flat_l[cr]]]
                release[hit] = True
                forced = ctx.feats.get("referee_plant")
                if forced is None:
                    forced = np.zeros(ctx.n, bool)
                forced[hit] = True
                ctx.feats["referee_plant"] = forced
                rep["shape_patches"] = int(ok.sum())
                rep["shape_points"] = int(hit.size)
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
