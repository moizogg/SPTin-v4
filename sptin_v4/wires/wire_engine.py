"""Wires (class 14 by default): free-hanging lines found by two RANSAC fits, no training.

1. candidates: undecided non-ground points >= WIRE_MIN_HAG that hang free (nothing in their fine
   top-view cell lower than the lowest candidate minus a clearance) and look like a line (PCA
   linearity, or SPT's wire/pole class).
2. candidates are linked into groups (points within WIRE_LINK_M); per group, sequential RANSAC:
   a straight line seen from above (2 points), then a parabola along it seen from the side (3 points).
   A span is kept when it is long, actually filled with points along its length, and sags (never arches).
   A parabola matches a real catenary to millimetres for normal sags (< ~5 % of the span).
3. recruit: every undecided raised point within WIRE_RECRUIT_M of a kept curve becomes wire, so wires
   stay continuous where they pass over trees or where only sparse points hit them.
Photogrammetry rarely rebuilds wires; there this step usually finds nothing and changes nothing.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _free_hanging(ctx: PipelineContext, cand: np.ndarray) -> np.ndarray:
    """Candidates with nothing (except other candidates) below them in their fine top-view cell."""
    r = C.WIRE_CELL_M
    xy = ctx.xyz[:, :2]
    ij = np.floor((xy - xy.min(0)) / r).astype(np.int64)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    _, inv = np.unique(key, return_inverse=True)
    nk = int(inv.max()) + 1
    hag = ctx.hag
    raised = (~ctx.is_ground) & (hag >= C.WIRE_BELOW_MIN_HAG)
    low_all = np.full(nk, np.inf)
    np.minimum.at(low_all, inv[raised], hag[raised])
    low_c = np.full(nk, np.inf)
    np.minimum.at(low_c, inv[cand], hag[cand])
    free_cell = low_all >= low_c - C.WIRE_CLEAR_M
    return cand & free_cell[inv]


class _CellIndex:
    """Points sorted by raster cell, to fetch only the points in a span's corridor."""

    def __init__(self, ctx: PipelineContext, sel: np.ndarray):
        ids = np.flatnonzero(sel)
        c = ctx.cell[ids]
        o = np.argsort(c, kind="stable")
        self.ids, self.c = ids[o], c[o]
        self.g = ctx.grid

    def corridor(self, origin, sp: dict, half_w: float, ext_lo: float, ext_hi: float) -> np.ndarray:
        g = self.g
        step = g.res / 2.0
        s = np.arange(sp["smin"] - ext_lo, sp["smax"] + ext_hi + step, step)
        w = np.arange(-half_w, half_w + step, step)
        u, n2 = sp["u"], np.array([-sp["u"][1], sp["u"][0]])
        xy = origin[:2] + sp["c"] + s[:, None, None] * u + w[None, :, None] * n2
        ix = np.floor((xy[..., 0].ravel() - g.x0) / g.res).astype(np.int64)
        iy = np.floor((xy[..., 1].ravel() - g.y0) / g.res).astype(np.int64)
        ok = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
        cells = np.unique(iy[ok] * g.nx + ix[ok])
        lo = np.searchsorted(self.c, cells, "left")
        hi = np.searchsorted(self.c, cells, "right")
        keep = hi > lo
        if not keep.any():
            return np.zeros(0, np.int64)
        return np.concatenate([self.ids[a:b] for a, b in zip(lo[keep], hi[keep])])


def _link_by_voxels(P: np.ndarray, size: float) -> np.ndarray:
    """Group points whose cubes of side ``size`` touch (26 neighbours). Much cheaper than linking point
    pairs inside dense crowns; groups are the same for thin line-like sets."""
    v = np.floor((P - P.min(0)) / size).astype(np.int64) + 1
    dims = v.max(0) + 2
    key = (v[:, 0] * dims[1] + v[:, 1]) * dims[2] + v[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    a_l, b_l = [], []
    for dx in (0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue          # half of the 26 offsets, each pair once
                nk = uk + (dx * dims[1] + dy) * dims[2] + dz
                pos = np.minimum(np.searchsorted(uk, nk), uk.size - 1)
                hit = uk[pos] == nk
                a_l.append(np.flatnonzero(hit))
                b_l.append(pos[hit])
    a_, b_ = np.concatenate(a_l), np.concatenate(b_l)
    g = coo_matrix((np.ones(a_.size), (a_, b_)), shape=(uk.size, uk.size))
    _, vcomp = connected_components(g, directed=False)
    return vcomp[inv]


def _ransac_spans(P: np.ndarray, H: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Sequential RANSAC on one group of points P (M,3), local coordinates. Returns kept spans."""
    spans: list[dict] = []
    rem = np.arange(len(P))
    tol_xy, tol_z = C.WIRE_TOL_XY_M, C.WIRE_TOL_Z_M
    tries = 0
    while rem.size >= C.WIRE_MIN_PTS and tries < C.WIRE_MAX_FITS:
        tries += 1
        Q = P[rem]
        # --- line from above (2-point hypotheses, scored all at once)
        nh = C.WIRE_RANSAC_HYP
        a = rng.integers(0, len(Q), nh)
        b = rng.integers(0, len(Q), nh)
        d = Q[b, :2] - Q[a, :2]
        L = np.linalg.norm(d, axis=1)
        ok = L >= 2.0
        if not ok.any():
            break
        a, d, L = a[ok], d[ok], L[ok]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / L[:, None]
        # score hypotheses on at most WIRE_SCORE_PTS points (memory), then take inliers on all
        sub = Q if len(Q) <= C.WIRE_SCORE_PTS else Q[rng.choice(len(Q), C.WIRE_SCORE_PTS, replace=False)]
        off = (sub[:, :2] @ nrm.T) - np.einsum("hi,hi->h", Q[a, :2], nrm)[None, :]     # (m,h)
        h = int(np.argmax((np.abs(off) < tol_xy).sum(0)))
        inl = np.flatnonzero(np.abs((Q[:, :2] - Q[a[h], :2]) @ nrm[h]) < tol_xy)
        if inl.size < C.WIRE_MIN_PTS:
            break
        # refit the line on its inliers
        c = Q[inl, :2].mean(0)
        u = np.linalg.svd(Q[inl, :2] - c, full_matrices=False)[2][0]
        n2 = np.array([-u[1], u[0]])
        inl = np.flatnonzero(np.abs((Q[:, :2] - c) @ n2) < tol_xy)
        s = (Q[inl, :2] - c) @ u
        z = Q[inl, 2]
        # --- parabola along the line (3-point hypotheses)
        best, bi = None, None
        if inl.size >= 3:
            k = rng.integers(0, inl.size, (C.WIRE_RANSAC_HYP, 3))
            S = s[k]
            Z = z[k]
            A = np.stack([S * S, S, np.ones_like(S)], -1)
            det = np.abs(np.linalg.det(A))
            good = det > 1e-6
            if good.any():
                coef = np.linalg.solve(A[good], Z[good][..., None])[..., 0]          # (h,3)
                pred = coef[:, 0:1] * s[None] ** 2 + coef[:, 1:2] * s[None] + coef[:, 2:3]
                sc = (np.abs(pred - z[None]) < tol_z).sum(1)
                j = int(np.argmax(sc))
                bi = np.flatnonzero(np.abs(pred[j] - z) < tol_z)
        if bi is not None and bi.size >= 3:
            Aw = np.stack([s[bi] ** 2, s[bi], np.ones(bi.size)], 1)
            best = np.linalg.lstsq(Aw, z[bi], rcond=None)[0]
            bi = np.flatnonzero(np.abs(best[0] * s * s + best[1] * s + best[2] - z) < tol_z)
        keep = False
        if best is not None and bi.size >= C.WIRE_MIN_PTS:
            ss = s[bi]
            smin, smax = float(ss.min()), float(ss.max())
            span = smax - smin
            nb = max(1, int(np.ceil(span / C.WIRE_COVER_BIN_M)))
            cover = np.unique(np.minimum(((ss - smin) / C.WIRE_COVER_BIN_M).astype(int), nb - 1)).size / nb
            # sag check: a hanging wire is convex (a >= 0); a straight taut one is fine too
            sag_ok = best[0] >= -C.WIRE_MAX_ARCH
            # a power line hangs well clear of the ground; fence top wires / rails at 2-3 m do not count
            clear = float(np.median(H[rem][inl][bi])) >= C.WIRE_MIN_SPAN_HAG
            keep = span >= C.WIRE_MIN_SPAN_M and cover >= C.WIRE_MIN_COVER and sag_ok and clear
            if keep:
                spans.append({"c": c, "u": u, "poly": best, "smin": smin, "smax": smax, "n": int(bi.size),
                              "cover": float(cover)})
        drop = inl[bi] if (keep and bi is not None) else inl
        rem = np.delete(rem, drop)
    return spans


def detect_wires(ctx: PipelineContext) -> None:
    ctx.reports["wires"] = {"spans": 0, "points": 0}
    if not C.WIRE_ENABLED:
        return
    lab = ctx.labels
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    cand = (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.WIRE_MIN_HAG)
    lin = np.nan_to_num(ctx.feats.get("linearity", np.zeros(ctx.n)), nan=0.0)
    line_like = lin >= C.WIRE_MIN_LINEARITY
    ps = ctx.probs.get("dales_struct") if ctx.probs else None
    if ps is not None:
        line_like |= np.nan_to_num(np.asarray(ps, np.float32), nan=0.0) >= C.WIRE_SPT_P
    cand &= line_like
    if cand.sum() < C.WIRE_MIN_PTS:
        return
    cand = _free_hanging(ctx, cand)
    idx = np.flatnonzero(cand)
    if idx.size < C.WIRE_MIN_PTS:
        return
    # thin the candidates (fitting needs far fewer points; recruiting later takes them all back)
    vk = np.floor(ctx.xyz[idx] / C.WIRE_THIN_M).astype(np.int64)
    vk -= vk.min(0)
    sp_ = vk.max(0) + 1
    _, first = np.unique((vk[:, 0] * sp_[1] + vk[:, 1]) * sp_[2] + vk[:, 2], return_index=True)
    n_cand_all = int(idx.size)
    idx = idx[np.sort(first)]
    o = ctx.xyz[idx].mean(0)
    P = ctx.xyz[idx] - o
    comp = _link_by_voxels(P, C.WIRE_LINK_M)
    rng = np.random.default_rng(0)
    spans: list[dict] = []
    # members of every group from one sort (scanning all candidates once per group was quadratic)
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(comp[order]) != 0, True])
    for gi in range(bounds.size - 1):
        m = order[bounds[gi]:bounds[gi + 1]]
        if m.size < C.WIRE_MIN_PTS:
            continue
        ext = np.ptp(P[m, :2], axis=0).max()
        if ext < C.WIRE_MIN_SPAN_M:
            continue
        # wires are line-shaped: a group covering much more ground than a few metres wide strip along
        # its length is canopy (woods), skip it
        cells = np.unique(np.floor(P[m, :2]).astype(np.int64), axis=0).shape[0]
        if cells > C.WIRE_MAX_GROUP_WIDTH_M * ext:
            continue
        sp = _ransac_spans(P[m], hag[idx[m]], rng)
        spans.extend(sp)
    # isolation: a real wire has (almost) nothing around it; a line found inside a tree crown is
    # surrounded by leaves. Count raised points in a shell around the curve against those on it.
    near_idx = _CellIndex(ctx, (~ctx.is_ground) & (hag >= C.WIRE_RECRUIT_MIN_HAG))
    kept = []
    for sp in spans:
        c, u, (a2, a1, a0) = sp["c"], sp["u"], sp["poly"]
        n2 = np.array([-u[1], u[0]])
        Pn = ctx.xyz[near_idx.corridor(o, sp, C.WIRE_SHELL_OUT_M + 0.5, 0.0, 0.0)] - o
        s_ = (Pn[:, :2] - c) @ u
        inside = (s_ >= sp["smin"]) & (s_ <= sp["smax"])
        lat = np.abs((Pn[:, :2] - c) @ n2)
        dz = np.abs(a2 * s_ * s_ + a1 * s_ + a0 - Pn[:, 2])
        dd = np.hypot(lat, dz)
        core = int((inside & (dd <= C.WIRE_RECRUIT_M)).sum())
        shell = int((inside & (dd > C.WIRE_SHELL_IN_M) & (dd <= C.WIRE_SHELL_OUT_M)).sum())
        sp["isolation"] = round(shell / max(core, 1), 2)
        if sp["isolation"] <= C.WIRE_MAX_SHELL_RATIO:
            kept.append(sp)
    ctx.reports["wire_isolation"] = sorted(sp["isolation"] for sp in spans)
    spans = kept
    if not spans:
        ctx.reports["wires"] = {"spans": 0, "points": 0, "candidates": n_cand_all}
        return
    # recruit: every undecided raised point near a kept curve (only points in the span's corridor)
    pool_idx = _CellIndex(ctx, (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.WIRE_RECRUIT_MIN_HAG))
    wire = np.zeros(ctx.n, bool)
    for sp in spans:
        c, u, (a2, a1, a0) = sp["c"], sp["u"], sp["poly"]
        n2 = np.array([-u[1], u[0]])
        ext = C.WIRE_WALK_MAX_M + C.WIRE_EXTEND_M
        pool = pool_idx.corridor(o, sp, C.WIRE_RECRUIT_M + 0.5, ext, ext)
        Pp = ctx.xyz[pool] - o
        s = (Pp[:, :2] - c) @ u
        on = (np.abs((Pp[:, :2] - c) @ n2) <= C.WIRE_RECRUIT_M) & (np.abs(a2 * s * s + a1 * s + a0 - Pp[:, 2]) <= C.WIRE_RECRUIT_M)
        lo, hi = sp["smin"] - C.WIRE_EXTEND_M, sp["smax"] + C.WIRE_EXTEND_M
        # walk along the curve past both ends (over trees the wire is not "free" but still follows its
        # curve): keep going while points keep following it, stop at a gap longer than WIRE_WALK_GAP_M
        ss = np.sort(s[on])
        if ss.size:
            j = np.searchsorted(ss, hi)
            while j < ss.size and ss[j] - hi <= C.WIRE_WALK_GAP_M and ss[j] - sp["smax"] <= C.WIRE_WALK_MAX_M:
                hi = ss[j]
                j += 1
            j = np.searchsorted(ss, lo) - 1
            while j >= 0 and lo - ss[j] <= C.WIRE_WALK_GAP_M and sp["smin"] - ss[j] <= C.WIRE_WALK_MAX_M:
                lo = ss[j]
                j -= 1
        sp["walk"] = (round(float(sp["smin"] - lo), 1), round(float(hi - sp["smax"]), 1))
        wire[pool[on & (s >= lo) & (s <= hi)]] = True
    lab[wire] = C.CLS_WIRE
    ctx.reports["wires"] = {"spans": len(spans), "points": int(wire.sum()), "candidates": n_cand_all,
                            "length_m": round(float(sum(s["smax"] - s["smin"] for s in spans)), 1)}
    ctx.wire_spans = [{**s, "o": o} for s in spans]
    logger.info("Wires: %s", ctx.reports["wires"])


def detect_towers(ctx: PipelineContext) -> None:
    """Towers (class 15): tall compact non-plant structures with fitted wires ending at them."""
    ctx.reports["towers"] = {"towers": 0, "points": 0}
    spans = getattr(ctx, "wire_spans", None)
    if not C.TOWER_ENABLED or not spans:
        return
    from scipy import ndimage
    g = ctx.grid
    H, W = g.shape
    lab = ctx.labels
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    cell = ctx.cell
    raised = (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.TOWER_CELL_MIN_HAG)
    if ctx.rgb is not None:
        from sptin_v4.vegetation.veg_engine import is_green
        raised &= ~is_green(ctx)
    occ = (np.bincount(cell[raised], minlength=H * W) > 0).reshape(H, W)
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3), bool))
    comp, k = ndimage.label(occ, structure=np.ones((3, 3), bool))
    if not k:
        return
    top = np.zeros(k + 1)
    pc = comp.ravel()[cell]
    sel = raised & (pc > 0)
    np.maximum.at(top, pc[sel], hag[sel])
    sl = ndimage.find_objects(comp)
    # wire ends (after walking), world coordinates
    ends = []
    for sp in spans:
        lo = sp["smin"] - sp.get("walk", (0, 0))[0]
        hi = sp["smax"] + sp.get("walk", (0, 0))[1]
        for t in (lo, hi):
            xy = sp["o"][:2] + sp["c"] + sp["u"] * t
            z = sp["o"][2] + sp["poly"][0] * t * t + sp["poly"][1] * t + sp["poly"][2]
            ends.append((xy[0], xy[1], z))
    ends = np.asarray(ends)
    ex = np.floor((ends[:, 0] - g.x0) / g.res).astype(int)
    ey = np.floor((ends[:, 1] - g.y0) / g.res).astype(int)
    reach = max(1, int(round(C.TOWER_ATTACH_M / g.res)))
    # absolute top height of every structure (ground + HAG of its highest point)
    zabs = np.full(k + 1, -np.inf)
    np.maximum.at(zabs, pc[sel], ctx.xyz[sel, 2])
    keep = np.zeros(k + 1, bool)
    n_end = n_through = 0
    diag = []
    for i in range(1, k + 1):
        s = sl[i - 1]
        hy, hx = (s[0].stop - s[0].start) * g.res, (s[1].stop - s[1].start) * g.res
        if top[i] < C.TOWER_MIN_H:
            continue
        cx0 = g.x0 + (s[1].start + s[1].stop) / 2 * g.res
        cy0 = g.y0 + (s[0].start + s[0].stop) / 2 * g.res
        dend = float(np.min(np.hypot(ends[:, 0] - cx0, ends[:, 1] - cy0)))
        rec = {"x": round(cx0, 1), "y": round(cy0, 1), "top_m": round(float(top[i]), 1),
               "size_m": round(max(hy, hx), 1), "nearest_wire_end_m": round(dend, 1)}
        if max(hy, hx) > C.TOWER_MAX_SIZE_M:
            rec["decision"] = "too big (merged with surroundings?)"
            diag.append(rec)
            continue
        near = ((ey >= s[0].start - reach) & (ey < s[0].stop + reach) & (ex >= s[1].start - reach)
                & (ex < s[1].stop + reach))
        if near.sum() >= C.TOWER_MIN_WIRE_ENDS:
            keep[i] = True
            n_end += 1
            rec["decision"] = f"tower: {int(near.sum())} wire ends"
            diag.append(rec)
            continue
        # suspension towers: wires do not end there, they pass through the top. Count fitted wires
        # passing over the footprint that the structure reaches up to (a tree under a line stays below)
        cy_, cx_ = np.nonzero(comp[s] == i)
        wx = g.x0 + (cx_ + s[1].start + 0.5) * g.res
        wy = g.y0 + (cy_ + s[0].start + 0.5) * g.res
        through = 0
        for sp in spans:
            o_ = sp["o"]
            dxy = np.c_[wx - o_[0], wy - o_[1]] - sp["c"]
            t = dxy @ sp["u"]
            lat = np.abs(dxy @ np.array([-sp["u"][1], sp["u"][0]]))
            lo = sp["smin"] - sp.get("walk", (0, 0))[0] - C.TOWER_ATTACH_M
            hi = sp["smax"] + sp.get("walk", (0, 0))[1] + C.TOWER_ATTACH_M
            on = (lat <= C.TOWER_ATTACH_M) & (t >= lo) & (t <= hi)
            if not on.any():
                continue
            tt = t[on]
            zw = o_[2] + sp["poly"][0] * tt * tt + sp["poly"][1] * tt + sp["poly"][2]
            if zabs[i] >= float(zw.min()) - C.TOWER_REACH_BELOW_WIRE_M:
                through += 1
        if through >= C.TOWER_MIN_WIRES_THROUGH:
            keep[i] = True
            n_through += 1
            rec["decision"] = f"tower: {through} wires through"
        else:
            rec["decision"] = f"rejected: {int(near.sum())} wire ends, {through} wires through"
        diag.append(rec)
    diag.sort(key=lambda r: -r["top_m"] * (r["size_m"] > 2))
    ctx.reports["tower_candidates"] = diag[:25]
    if not keep.any():
        return
    foot = ndimage.binary_dilation(keep[comp], iterations=1)
    pts = foot.ravel()[cell] & (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.TOWER_POINT_MIN_HAG)
    lab[pts] = C.CLS_TOWER
    ctx.reports["towers"] = {"towers": int(keep.sum()), "points": int(pts.sum()), "by_wire_ends": n_end,
                             "by_wires_through": n_through}
    logger.info("Towers: %s", ctx.reports["towers"])


def detect_poles(ctx: PipelineContext) -> None:
    """Poles (class 64 by default): thin tall columns standing from near the ground (street lights, masts,
    electricity poles), not green. Wires attached are not required."""
    ctx.reports["poles"] = {"poles": 0, "points": 0}
    if not C.POLE_ENABLED:
        return
    from scipy import ndimage
    g = ctx.grid
    H, W = g.shape
    lab = ctx.labels
    hag = np.nan_to_num(ctx.hag, nan=0.0)
    cell = ctx.cell
    raised = (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.POLE_CELL_MIN_HAG)
    green = np.zeros(ctx.n, bool)
    if ctx.rgb is not None:
        from sptin_v4.vegetation.veg_engine import is_green
        green = is_green(ctx)
    n = H * W
    # thinness is judged on everything raised (leaves too): a trunk under its crown is not a pole
    anyr = (~ctx.is_ground) & (hag >= C.POLE_CELL_MIN_HAG)
    occ = (np.bincount(cell[anyr], minlength=n) > 0).reshape(H, W)
    comp, k = ndimage.label(occ, structure=np.ones((3, 3), bool))
    if not k:
        return
    pc = comp.ravel()[cell]
    sel = anyr & (pc > 0)
    top = np.zeros(k + 1)
    np.maximum.at(top, pc[sel], hag[sel])
    low = np.full(k + 1, np.inf)
    np.minimum.at(low, pc[sel], hag[sel])
    gshare = np.bincount(pc[sel], weights=green[sel].astype(float), minlength=k + 1) / np.maximum(
        np.bincount(pc[sel], minlength=k + 1), 1)
    # thinness: a pole fits in a small square at every height; we use its whole top-view extent
    sl = ndimage.find_objects(comp)
    keep = np.zeros(k + 1, bool)
    for i in range(1, k + 1):
        s = sl[i - 1]
        w = max(s[0].stop - s[0].start, s[1].stop - s[1].start) * g.res
        if (w <= C.POLE_MAX_WIDTH_M and top[i] >= C.POLE_MIN_H and low[i] <= C.POLE_MAX_BASE_H
                and gshare[i] < C.POLE_MAX_GREEN):
            keep[i] = True
    if not keep.any():
        return
    pts = keep[pc] & (pc > 0) & (~ctx.is_ground) & (lab == C.CLS_UNDECIDED) & (hag >= C.POLE_CELL_MIN_HAG)
    lab[pts] = C.CLS_POLE
    ctx.reports["poles"] = {"poles": int(keep.sum()), "points": int(pts.sum())}
    logger.info("Poles: %s", ctx.reports["poles"])
