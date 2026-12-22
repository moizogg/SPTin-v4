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
    """Candidates that hang in open air: per fine top-view cell, occupied 0.5 m height bins (all non-ground
    points) are merged into vertical runs; a candidate passes when its run is thin, has an empty air gap
    below it, and either open sky or another clear gap above it (stacked conductors). Inside a tree crown
    leaves continue above and below; a wire over a forest still has air under it."""
    r, zb = C.WIRE_CELL_M, C.WIRE_ZBIN_M
    sel = np.flatnonzero((~ctx.is_ground) & (np.nan_to_num(ctx.hag, nan=0.0) >= C.WIRE_BELOW_MIN_HAG))
    if sel.size == 0:
        return cand & False
    xyz = ctx.xyz[sel]
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / r).astype(np.int64)
    col = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    iz = np.floor((xyz[:, 2] - xyz[:, 2].min()) / zb).astype(np.int64)
    key = col * (int(iz.max()) + 2) + iz
    ub, inv = np.unique(key, return_inverse=True)          # occupied bins, sorted by column then height
    bcol = ub // (int(iz.max()) + 2)
    biz = ub % (int(iz.max()) + 2)
    # vertical runs of consecutive occupied bins within a column
    new_run = np.r_[True, (bcol[1:] != bcol[:-1]) | (biz[1:] != biz[:-1] + 1)]
    run = np.cumsum(new_run) - 1
    r_start = np.flatnonzero(new_run)
    r_end = np.r_[r_start[1:], ub.size] - 1
    r_col = bcol[r_start]
    r_lo, r_hi = biz[r_start], biz[r_end]
    same_below = np.r_[False, r_col[1:] == r_col[:-1]]
    same_above = np.r_[r_col[:-1] == r_col[1:], False]
    gap_below = np.where(same_below, (r_lo - np.r_[0, r_hi[:-1]] - 1) * zb, np.inf)
    gap_above = np.where(same_above, (np.r_[r_lo[1:], 0] - r_hi - 1) * zb, np.inf)
    thick = (r_hi - r_lo + 1) * zb
    ok_run = (thick <= C.WIRE_MAX_RUN_M) & (gap_below >= C.WIRE_GAP_BELOW_M) & (gap_above >= C.WIRE_GAP_ABOVE_M)
    ok_pt = np.zeros(ctx.n, bool)
    ok_pt[sel] = ok_run[run[inv]]
    return cand & ok_pt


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
    if C.WIRE_SUPPORT_ENABLED:
        from sptin_v4.wires.wire_support import check_spans
        check_spans(ctx)
    logger.info("Wires: %s", ctx.reports["wires"])


def _obb(xy: np.ndarray) -> tuple[float, float]:
    """Oriented box (2D PCA) side lengths (major, minor) of a set of points / cell centres."""
    if len(xy) < 3:
        return 0.0, 0.0
    c = xy - xy.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    p = c @ v[:, ::-1]
    span = p.max(0) - p.min(0)
    return float(span[0]), float(span[1])


def _wire_ends(spans) -> np.ndarray:
    ends = []
    for sp in spans:
        lo = sp["smin"] - sp.get("walk", (0, 0))[0]
        hi = sp["smax"] + sp.get("walk", (0, 0))[1]
        for t in (lo, hi):
            xy = sp["o"][:2] + sp["c"] + sp["u"] * t
            z = sp["o"][2] + sp["poly"][0] * t * t + sp["poly"][1] * t + sp["poly"][2]
            ends.append((xy[0], xy[1], z))
    return np.asarray(ends)


def _wire_gate(spans, ends: np.ndarray, wxy: np.ndarray, ztop: float) -> tuple[int, int]:
    """(wire ends within TOWER_ATTACH_M of the cells, fitted wires passing over the cells that the
    structure reaches up to)."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(wxy).query(ends[:, :2], k=1)
    n_end = int((d <= C.TOWER_ATTACH_M).sum())
    through = 0
    for sp in spans:
        o_ = sp["o"]
        dxy = wxy - o_[:2] - sp["c"]
        t = dxy @ sp["u"]
        lat = np.abs(dxy @ np.array([-sp["u"][1], sp["u"][0]]))
        lo = sp["smin"] - sp.get("walk", (0, 0))[0] - C.TOWER_ATTACH_M
        hi = sp["smax"] + sp.get("walk", (0, 0))[1] + C.TOWER_ATTACH_M
        on = (lat <= C.TOWER_ATTACH_M) & (t >= lo) & (t <= hi)
        if not on.any():
            continue
        tt = t[on]
        zw = o_[2] + sp["poly"][0] * tt * tt + sp["poly"][1] * tt + sp["poly"][2]
        if ztop >= float(zw.min()) - C.TOWER_REACH_BELOW_WIRE_M:
            through += 1
    return n_end, through


def _grow_down(P: np.ndarray, H: np.ndarray, seed: np.ndarray, vox: float) -> np.ndarray:
    """Grow a tower from its upper seed points downward through 0.5 m voxels, one 1 m height slice at a
    time. If a slice suddenly spreads much wider than the one above (legs reaching a yard, brush or a
    building), only voxels straight under the slice above are taken. Returns a point mask."""
    v = np.floor((P - P.min(0)) / vox).astype(np.int64)
    dims = v.max(0) + 3
    key = ((v[:, 0] + 1) * dims[1] + (v[:, 1] + 1)) * dims[2] + (v[:, 2] + 1)
    uk, inv = np.unique(key, return_inverse=True)
    vh = np.zeros(uk.size)
    np.add.at(vh, inv, H)
    vh /= np.bincount(inv, minlength=uk.size)
    acc = np.zeros(uk.size, bool)
    acc[np.unique(inv[seed])] = True
    vx = (uk // (dims[1] * dims[2])) - 1
    vy = (uk // dims[2]) % dims[1] - 1
    xy_key = vx * dims[1] + vy

    def has(keys):
        pos = np.minimum(np.searchsorted(uk, keys), uk.size - 1)
        return (uk[pos] == keys) & acc[pos]

    seed_h = vh[acc].min() if acc.any() else 0.0
    prev_xy = np.unique(xy_key[acc & (vh < seed_h + 1.0)])
    for h in np.arange(np.floor(seed_h) - 1.0, -1.0, -1.0):
        sl = np.flatnonzero(~acc & (vh >= h) & (vh < h + 1.0))
        if sl.size == 0:
            continue
        touch = np.zeros(sl.size, bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (1, 2):
                    touch |= has(uk[sl] + (dx * dims[1] + dy) * dims[2] + dz)
        if not touch.any():
            continue
        # spread within the slice from the touching voxels (connected 26-neighbours inside the slice)
        sk = uk[sl]
        a_l, b_l = [], []
        for dx in (0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (dx, dy, dz) <= (0, 0, 0):
                        continue
                    nk = sk + (dx * dims[1] + dy) * dims[2] + dz
                    pos = np.minimum(np.searchsorted(sk, nk), sk.size - 1)
                    hit = sk[pos] == nk
                    a_l.append(np.flatnonzero(hit))
                    b_l.append(pos[hit])
        a_, b_ = np.concatenate(a_l), np.concatenate(b_l)
        g = coo_matrix((np.ones(a_.size), (a_, b_)), shape=(sk.size, sk.size))
        _, lab = connected_components(g, directed=False)
        grown = np.isin(lab, np.unique(lab[touch]))
        new_xy = np.unique(xy_key[sl[grown]])
        if new_xy.size > C.TOWER_AREA_JUMP * max(prev_xy.size, 4) and new_xy.size * vox * vox > C.TOWER_AREA_JUMP_MIN_M2:
            # area explosion: keep only voxels straight under the slice above (+- 1 voxel)
            near = np.zeros(sl.size, bool)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    near |= np.isin(xy_key[sl] + dx * dims[1] + dy, prev_xy)
            grown = near
            new_xy = np.unique(xy_key[sl[grown]])
        acc[sl[grown]] = True
        if new_xy.size:
            prev_xy = new_xy
    return acc[inv]


def detect_towers(ctx: PipelineContext) -> None:
    """Towers / gantries (class 15). Seeds are non-green undecided structures high above ground (where
    yard equipment, fences and brush have dropped away), sized with an oriented box (pylon or gantry
    shape), confirmed by the wires (ends at it, or wires passing over it that it reaches up to), then grown
    downward in 3D with an area-explosion stop."""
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
    und = (~ctx.is_ground) & (lab == C.CLS_UNDECIDED)
    green = np.zeros(ctx.n, bool)
    if ctx.rgb is not None:
        from sptin_v4.vegetation.veg_engine import is_green
        green = is_green(ctx)
    # wire points next to poles: near a pole the wire bends (cusp) and the fitted curve misses its last
    # metres. Follow each wire in its own vertical plane: starting from its wire points, take undecided
    # points that lie on the wire's line in plan (within WIRE_RECRUIT_M) and touch the chain (<= 0.6 m),
    # moving along the wire, never steeper than 45 degrees, so the chain cannot climb down a pole.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    idxw = _CellIndex(ctx, (~ctx.is_ground) & ((lab == C.CLS_UNDECIDED) | (lab == C.CLS_WIRE))
                      & (hag >= C.WIRE_RECRUIT_MIN_HAG))
    tol = C.WIRE_RECRUIT_M
    e = C.TOWER_WIRE_EXTEND_M
    n_ext = 0
    # only points hanging in open air may join (leaves of a tree under the line do not)
    free = np.zeros(ctx.n, bool)
    if spans:
        free = _free_hanging(ctx, und & (hag >= C.WIRE_RECRUIT_MIN_HAG))
        # stacked conductors close above each other can fail the open-air test; a point that is neither
        # green nor vegetation for SPT may still join
        pv_ = ctx.probs.get("dales_veg") if ctx.probs else None
        if pv_ is not None:
            free |= (np.asarray(pv_, np.float32) < 0.5) & ~green
    for sp in spans:
        o_ = sp["o"]
        cand = idxw.corridor(o_, sp, tol + 0.5, e, e)
        if cand.size < 2:
            continue
        Pq = ctx.xyz[cand] - o_
        d2 = Pq[:, :2] - sp["c"]
        t = d2 @ sp["u"]
        lat = np.abs(d2 @ np.array([-sp["u"][1], sp["u"][0]]))
        dout = np.maximum(np.maximum(sp["smin"] - t, t - sp["smax"]), 0.0)
        dzc = np.abs(sp["poly"][0] * t * t + sp["poly"][1] * t + sp["poly"][2] - Pq[:, 2])
        isw0 = lab[cand] == C.CLS_WIRE
        ok = (lat <= tol) & (t >= sp["smin"] - e) & (t <= sp["smax"] + e) \
            & (isw0 | (free[cand] & (dzc <= 1.0 + 0.2 * dout)))
        cand, t, zq = cand[ok], t[ok], Pq[ok, 2]
        isw = lab[cand] == C.CLS_WIRE
        if cand.size < 2 or not isw.any() or isw.all():
            continue
        SZ = np.c_[t, zq]
        pr = cKDTree(SZ).query_pairs(0.6, output_type="ndarray")
        if pr.size == 0:
            continue
        flat = np.abs(SZ[pr[:, 0], 1] - SZ[pr[:, 1], 1]) <= np.abs(SZ[pr[:, 0], 0] - SZ[pr[:, 1], 0]) + 0.1
        pr = pr[flat]
        m = cand.size
        g_ = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(m, m))
        _, cc = connected_components(g_, directed=False)
        good = np.zeros(cc.max() + 1, bool)
        good[cc[isw]] = True
        take = cand[good[cc] & ~isw & (lab[cand] == C.CLS_UNDECIDED)]
        lab[take] = C.CLS_WIRE
        n_ext += int(take.size)
    und = (~ctx.is_ground) & (lab == C.CLS_UNDECIDED)
    ctx.reports["wire_end_points"] = n_ext
    seed_pts = und & ~green & (hag >= C.TOWER_SEED_HAG)
    occ = (np.bincount(cell[seed_pts], minlength=H * W) > 0).reshape(H, W)
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3), bool))
    comp, k = ndimage.label(occ, structure=np.ones((3, 3), bool))
    if not k:
        return
    ends = _wire_ends(spans)
    pc = comp.ravel()[cell]
    sel = seed_pts & (pc > 0)
    order = np.argsort(pc[sel], kind="stable")
    sidx = np.flatnonzero(sel)[order]
    bnd = np.flatnonzero(np.r_[True, np.diff(pc[sidx]) != 0, True])
    tower = np.zeros(ctx.n, bool)
    diag = []
    n_t = 0
    n_hang = 0
    # per component: its cells and its high points, grouped once (scanning the whole grid and every point
    # once per tall object was the slow part on large drone areas with hundreds of trees)
    compf = comp.ravel()
    c_order = np.argsort(compf, kind="stable")
    c_bnd = np.searchsorted(compf[c_order], np.arange(k + 2))
    hi_idx = np.flatnonzero((~ctx.is_ground) & (hag >= C.TOWER_SEED_HAG))
    hi_c = compf[cell[hi_idx]]
    h_order = np.argsort(hi_c, kind="stable")
    hi_sorted = hi_idx[h_order]
    h_bnd = np.searchsorted(hi_c[h_order], np.arange(k + 2))
    pv_all = np.asarray(ctx.probs["dales_veg"], np.float32) if (ctx.probs and ctx.probs.get("dales_veg") is not None) else None
    for bi in range(bnd.size - 1):
        pts = sidx[bnd[bi]:bnd[bi + 1]]
        i = int(pc[pts[0]])
        if pts.size < C.TOWER_SEED_MIN_PTS:
            continue
        hmax = float(np.percentile(hag[pts], 98))
        if hmax < C.TOWER_GANTRY_MIN_H:
            continue
        cells_i = c_order[c_bnd[i]:c_bnd[i + 1]]
        cy_, cx_ = np.divmod(cells_i, W)
        wxy = np.c_[g.x0 + (cx_ + 0.5) * g.res, g.y0 + (cy_ + 0.5) * g.res]
        lmaj, lmin = _obb(wxy)
        lmaj += g.res
        lmin += g.res
        pylon = hmax >= C.TOWER_MIN_H and lmaj <= C.TOWER_PYLON_MAX_MAJOR_M and lmin <= C.TOWER_PYLON_MAX_MINOR_M
        gantry = lmaj <= C.TOWER_GANTRY_MAX_MAJOR_M and lmin <= C.TOWER_GANTRY_MAX_MINOR_M
        rec = {"x": round(float(wxy[:, 0].mean()), 1), "y": round(float(wxy[:, 1].mean()), 1),
               "top_m": round(hmax, 1), "obb_m": (round(lmaj, 1), round(lmin, 1))}
        if not (pylon or gantry):
            rec["decision"] = "rejected: shape (too wide in both directions)"
            diag.append(rec)
            continue
        # judge the seed on ALL its high points, leaves included: a tree touching a line is mostly green
        # (or vegetation for SPT); steel is not
        allhi = np.sort(hi_sorted[h_bnd[i]:h_bnd[i + 1]])
        gsh = float(green[allhi].mean()) if allhi.size else 0.0
        vsh = float(np.nanmean(pv_all[allhi])) if (pv_all is not None and allhi.size) else 0.0
        rec["green"], rec["spt_veg"] = round(gsh, 2), round(vsh, 2)
        if gsh > C.TOWER_MAX_GREEN or vsh > C.TOWER_MAX_SPT_VEG:
            rec["decision"] = "rejected: plant (green / SPT vegetation)"
            diag.append(rec)
            continue
        n_end, through = _wire_gate(spans, ends, wxy, float(ctx.xyz[pts, 2].max()))
        if n_end < C.TOWER_MIN_WIRE_ENDS and through < C.TOWER_MIN_WIRES_THROUGH:
            rec["decision"] = f"rejected: {n_end} wire ends, {through} wires through"
            diag.append(rec)
            continue
        # grow downward from the seed inside the oriented footprint (+ margin)
        x0, y0 = wxy.min(0) - C.TOWER_GROW_MARGIN_M
        x1, y1 = wxy.max(0) + C.TOWER_GROW_MARGIN_M
        box = und & (ctx.xyz[:, 0] >= x0) & (ctx.xyz[:, 0] <= x1) & (ctx.xyz[:, 1] >= y0) & (ctx.xyz[:, 1] <= y1) \
            & (hag >= C.TOWER_POINT_MIN_HAG) & ~tower
        bidx = np.flatnonzero(box)
        is_seed = np.isin(bidx, pts)
        grown = _grow_down(ctx.xyz[bidx], hag[bidx], is_seed, C.TOWER_VOXEL_M)
        gidx = bidx[grown]
        base = float(hag[gidx].min()) if gidx.size else 99.0
        if base > C.TOWER_MAX_BASE_HAG:
            # nothing reaches down to the ground: a clump of wire points hanging in the air next to a
            # pole (where several wires meet and the fit missed them), not a standing structure
            hang = gidx if through + n_end > 0 else gidx[:0]
            lab[hang] = C.CLS_WIRE
            und[hang] = False
            n_hang += int(hang.size)
            rec["decision"] = f"rejected: hanging (lowest point {base:.1f} m above ground), {int(hang.size)} points -> wire"
            diag.append(rec)
            continue
        if pylon:
            # a pylon / pole reaches out from its stem only as far as its arms: points farther out in plan
            # (wires running away from it) are not tower
            low_ = gidx[hag[gidx] < 0.5 * hmax]
            if low_.size >= 3:
                cxy = np.median(ctx.xyz[low_, :2], axis=0)
                r_stem = float(np.percentile(np.linalg.norm(ctx.xyz[low_, :2] - cxy, axis=1), 90))
                reach = r_stem + max(C.TOWER_MIN_REACH_M, C.TOWER_REACH_FRAC * hmax)
                far = np.linalg.norm(ctx.xyz[gidx, :2] - cxy, axis=1) > reach
                if far.any():
                    lab[gidx[far]] = C.CLS_WIRE
                    und[gidx[far]] = False
                    n_hang += int(far.sum())
                    gidx = gidx[~far]
        tower[gidx] = True
        n_t += 1
        rec["decision"] = f"tower ({'pylon' if pylon else 'gantry'}): {n_end} wire ends, {through} through, {int(gidx.size)} points"
        diag.append(rec)
    ctx.reports["hanging_wire_points"] = n_hang
    diag.sort(key=lambda r: -r["top_m"])
    ctx.reports["tower_candidates"] = diag[:25]
    lab[tower] = C.CLS_TOWER
    ctx.reports["towers"] = {"towers": n_t, "points": int(tower.sum())}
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
