"""Colour-free crown check for clouds without laser echoes (drone photogrammetry).

Runs after the classes are assembled. Two steps, both only on raised points:
  1. crown fill: tree_referee_v2's crown map (surface roughness and curvature, point thickness and
     scatter, protected roof facets, strict seed gate, roof-underneath test). Inside released crowns,
     building and unclassified points become vegetation. Its "vegetation on a flat facet becomes
     building" step is OFF here (it turned flat hedge tops into building on Ouistreham).
  2. spot fill: small building patches (<= spot_max_m2) whose ring is mostly vegetation become
     vegetation (smooth bits of a crown top that photo matching drapes flat).

The crown code below (DEFAULTS ... run) is tree_referee_v2.py, written separately and copied in
unchanged except: no laspy/CLI, ValueError instead of SystemExit, and the veg_to_building switch.
"""
import logging
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator

from sptin_v4 import config as C

logger = logging.getLogger(__name__)

DEFAULTS = dict(
    cell=0.5,            # top-surface raster cell (m)
    min_height=2.0,      # tree candidates must be this high above ground (m) (lidR th_tree = 2)
    gate=1.5,            # neighbours more than this above/below the centre are ignored in the
                         # surface fits, so a roof edge (a step) does not look rough (m)
    # cue ramps: (lo, hi, weight)
    plane_rms=(0.06, 0.25, 1.0),   # RMS distance to best plane over 2.5 m window (m)
    quad_rms=(0.04, 0.18, 1.5),    # RMS distance to best quadric (curved surface) (m)
    sigma3=(0.04, 0.20, 1.0),      # point-level thickness sqrt(lambda3) in a 1.5 m box (m)
    scatter=(0.01, 0.10, 0.5),     # point-level scattering lambda3/lambda1
    multi_ret=(0.15, 0.50, 1.0),   # share of elevated points from multi-return pulses (LiDAR)
    penetr=(0.05, 0.30, 1.0),      # share of elevated points > 1 m under the top surface (LiDAR)
    p_tree=0.5,          # cell is tree if fused evidence >= this
    p_edge=0.35,         # weaker evidence accepted when growing a crown outwards (edges)
    edge_grow=2,         # cells (x0.5 m) a crown may grow into its rim
    smooth_sigma=1.0,    # Gaussian smoothing of the evidence map (cells)
    min_crown_area=4.0,  # m^2; smaller blobs are dropped (lidR/Rottensteiner use 3-40 m^2)
    facet_min_area=4.0,  # m^2; flat or smoothly curved facets this big are protected as roof
    facet_plane_rms=0.05,
    facet_quad_rms=0.035,
    facet_max_dz=0.25,   # neighbouring facet cells must join within this height step (m)
    facet_share_max=0.5, # a crown made mostly of protected facet cells is rejected
    wire_linearity=0.85, # points this linear (and thin) are never moved (wires, cables)
    planar_keep_sigma3=0.035,  # referee: a 'building' point this thin stays building
    skin=0.7,            # point-level cell cues use only points this close to the top surface (m),
                         # so wall points under a roof edge do not make the edge look rough
    edge_cover=0.8,      # a cell whose 2.5 m window keeps < 80% of neighbours after gating sits on
                         # a step (roof edge or crown edge); there echo and point cues count 1/4
    edge_weight=0.25,
    rim_width=3,         # cells (x0.5 m) around a crown where single points are judged one by one
    point_p=0.5,         # point-level evidence needed in the rim
    roof_enclosed=0.6,   # a small blob ringed by roof this much is rooftop equipment ...
    equip_max_area=30.0, # ... if smaller than this (m^2) ...
    equip_echo=0.5,      # ... unless (LiDAR) most of its points are multi-return
    rim_strip_width=3.0, # a strip narrower than this (m), 3x longer than wide ...
    rim_strip_facet=0.25,# ... with this share of roof facet around it is a parapet, not a crown
    p_flip=0.6,          # referee: crown (median) or cell evidence needed to overrule the classifier ...
    p_core_min=0.4,      # ... and no single core cell below this
    point_flip=0.6,      # ... or the point's own evidence
    max_noise_factor=1.5,
    seed_gate="auto",    # "auto" (on without echoes), True or False
    seed_area=25.0,      # m2 of thick crown core needed to release a crown (Moiz's rule: 25)
    seed_open=2.5,       # m, opening width: bands thinner than this cannot be a seed
    seed_nz=0.90,        # median |nz| of the seed must be at most this (crowns 0.77-0.86,
                         # flat or sheet roofs ~0.99, equipment ~0.94 on Multan)
    seed_ev=0.5, seed_ring=1.5, seed_ring_facet=0.5, seed_reach=0.0,         # median tree evidence of the seed
    uncl_mode="seed",   # unclassified points: "crown" = any accepted crown, "seed" = only
                         # released crowns, "away" = released crowns or crowns not touching roof
    rim_max_half_width=1.25,  # m; a crown is at least this 'thick' (half-width) somewhere
    min_nbrs=10,         # point shape is trusted only with this many neighbours in its 1.5 m box
    ref_noise=0.010,     # ground plane RMS (m) the flatness limits were set for (a modern survey)
    auto_cell=True,
)

PHOTO_OVERRIDES = dict(   # dense image matching drapes a smooth skin over crowns
    plane_rms=(0.04, 0.18, 1.0),
    quad_rms=(0.03, 0.12, 1.5),
    sigma3=(0.03, 0.14, 1.0),
)


def smoothstep(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------------------
# Ground and height above ground
# --------------------------------------------------------------------------------------
def ground_model(xyz, cls, ground_codes, cell, origin, shape):
    g = np.isin(cls, ground_codes)
    if g.sum() < 10:
        raise ValueError("too few ground points")
    gx = xyz[g]
    # one point per 1 m cell (lowest) to keep the triangulation small
    k = np.floor((gx[:, :2] - origin) / 1.0).astype(np.int64)
    key = k[:, 0] * 1_000_003 + k[:, 1]
    order = np.lexsort((gx[:, 2], key))
    _, first = np.unique(key[order], return_index=True)
    gp = gx[order][first]
    interp = LinearNDInterpolator(gp[:, :2], gp[:, 2])
    def dtm_at(xy):
        z = interp(xy)
        bad = np.isnan(z)
        if bad.any():
            _, nn = cKDTree(gp[:, :2]).query(xy[bad])
            z[bad] = gp[nn, 2]
        return z
    ny, nx = shape
    cy, cx = np.mgrid[0:ny, 0:nx]
    cxy = np.c_[origin[0] + (cx.ravel() + 0.5) * cell, origin[1] + (cy.ravel() + 0.5) * cell]
    dtm = dtm_at(cxy).reshape(shape)
    return dtm_at, dtm


# --------------------------------------------------------------------------------------
# Point-level shape: covariance of a 3x3x3 block of voxels (a ~1.5 m box), fully vectorised
# (the voxel-pyramid trick of Hackel et al. 2016, one scale here).
# --------------------------------------------------------------------------------------
def voxel_shape_features(xyz, s=0.5):
    o = xyz.min(0)
    p = xyz - o
    ijk = np.floor(p / s).astype(np.int64)
    M = 1 << 20
    key = (ijk[:, 0] * M + ijk[:, 1]) * M + ijk[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv).astype(float)
    m = [np.bincount(inv, p[:, a]) for a in range(3)]
    mm = {}
    for a in range(3):
        for b in range(a, 3):
            mm[a, b] = np.bincount(inv, p[:, a] * p[:, b])
    ci = uk // (M * M); cj = (uk // M) % M; ck = uk % M
    N = n.copy(); S = [x.copy() for x in m]; SS = {k: v.copy() for k, v in mm.items()}
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == dj == dk == 0:
                    continue
                nk = ((ci + di) * M + (cj + dj)) * M + (ck + dk)
                pos = np.searchsorted(uk, nk)
                pos[pos >= len(uk)] = 0
                ok = uk[pos] == nk
                src = pos[ok]
                N[ok] += n[src]
                for a in range(3):
                    S[a][ok] += m[a][src]
                for k2 in SS:
                    SS[k2][ok] += mm[k2][src]
    mu = np.stack([S[a] / N for a in range(3)], 1)
    C = np.empty((len(uk), 3, 3))
    for (a, b), v in SS.items():
        C[:, a, b] = C[:, b, a] = v / N - mu[:, a] * mu[:, b]
    C += np.eye(3) * 1e-8
    w, V = np.linalg.eigh(C)            # ascending
    w = np.clip(w, 0, None)
    l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]
    feat = dict(
        sigma3=np.sqrt(l3),
        scatter=l3 / np.maximum(l1, 1e-12),
        linearity=(l1 - l2) / np.maximum(l1, 1e-12),
        nz=np.abs(V[:, 2, 0]),
        npts=N,
    )
    return {k: v[inv] for k, v in feat.items()}


# --------------------------------------------------------------------------------------
# Top-surface (DSM) shape: height-gated plane and quadric fits over a 5x5 window (2.5 m).
# Neighbours more than `gate` metres above or below are left out, so a roof edge that drops
# to the ground stays smooth, while a crown's leaves and gaps stay rough.
# --------------------------------------------------------------------------------------
def gated_surface_fits(dsm, valid, cell, gate, half=2):
    ny, nx = dsm.shape
    P = np.pad(dsm, half, constant_values=np.nan)
    V = np.pad(valid, half, constant_values=False)
    offs = [(dy, dx) for dy in range(-half, half + 1) for dx in range(-half, half + 1)]
    def phi_q(dx, dy):
        x, y = dx * cell, dy * cell
        return np.array([x * x, x * y, y * y, x, y, 1.0])
    A6 = np.zeros((ny, nx, 6, 6)); b6 = np.zeros((ny, nx, 6))
    A3 = np.zeros((ny, nx, 3, 3)); b3 = np.zeros((ny, nx, 3))
    W = np.zeros((ny, nx))
    zc = dsm
    shifted = []
    for dy, dx in offs:
        zn = P[half + dy: half + dy + ny, half + dx: half + dx + nx]
        vn = V[half + dy: half + dy + ny, half + dx: half + dx + nx]
        w = (vn & valid & (np.abs(zn - zc) <= gate)).astype(float)
        zr = np.where(w > 0, zn - np.where(valid, zc, 0), 0.0)
        f6 = phi_q(dx, dy); f3 = f6[3:]
        A6 += w[..., None, None] * np.outer(f6, f6)
        b6 += (w * zr)[..., None] * f6
        A3 += w[..., None, None] * np.outer(f3, f3)
        b3 += (w * zr)[..., None] * f3
        W += w
        shifted.append((w, zr, f6))
    ok6 = W >= 10
    ok3 = W >= 5
    reg6 = np.eye(6) * 1e-6; reg3 = np.eye(3) * 1e-6
    c6 = np.zeros((ny, nx, 6)); c3 = np.zeros((ny, nx, 3))
    c6[ok6] = np.linalg.solve(A6[ok6] + reg6, b6[ok6][..., None])[..., 0]
    c3[ok3] = np.linalg.solve(A3[ok3] + reg3, b3[ok3][..., None])[..., 0]
    r6 = np.zeros((ny, nx)); r3 = np.zeros((ny, nx))
    for w, zr, f6 in shifted:
        r6 += w * (zr - c6 @ f6) ** 2
        r3 += w * (zr - c3 @ f6[3:]) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(r6 / W); pl = np.sqrt(r3 / W)
    q[~ok6] = np.nan; pl[~ok3] = np.nan
    # surface normal from the plane fit (slope terms)
    nzc = 1.0 / np.sqrt(1 + c3[..., 0] ** 2 + c3[..., 1] ** 2)
    nzc[~ok3] = np.nan
    return pl, q, nzc, W / len(offs)


# --------------------------------------------------------------------------------------
def run(xyz, cls, rn=None, nr=None, mode="referee", sensor="auto", ground_codes=(2,),
        building_class=6, veg_class=5, unclassified_class=1, params=None, log=print):
    P = dict(DEFAULTS)
    t0 = time.time()
    has_returns = nr is not None and (nr > 1).mean() > 0.02
    if sensor == "auto":
        sensor = "lidar" if has_returns else "photo"
    if sensor == "photo":
        P.update(PHOTO_OVERRIDES)
    if params:
        P.update(params)
    use_echo = sensor == "lidar" and has_returns
    log(f"sensor={sensor} echo_cues={'on' if use_echo else 'off'} points={len(xyz)}")

    cell = P["cell"]
    if P.get("auto_cell", True):
        # make cells big enough to hold ~4 top-surface points (sparse or old surveys)
        area = np.ptp(xyz[:, 0]) * np.ptp(xyz[:, 1])
        first = (rn == 1) if rn is not None else np.ones(len(xyz), bool)
        dens = first.sum() / max(area, 1.0)
        cell = float(min(1.0, max(cell, np.sqrt(4.0 / max(dens, 1e-6)))))
        cell = round(cell * 4) / 4
    origin = xyz[:, :2].min(0) - cell
    ij = np.floor((xyz[:, :2] - origin) / cell).astype(np.int64)
    nx, ny = ij[:, 0].max() + 2, ij[:, 1].max() + 2
    shape = (ny, nx)
    flat = ij[:, 1] * nx + ij[:, 0]

    dtm_at, dtm = ground_model(xyz, cls, ground_codes, cell, origin, shape)
    hag = xyz[:, 2] - dtm_at(xyz[:, :2])
    noise = np.isin(cls, (7, 18))

    # top surface (highest non-noise point per cell), small holes filled from neighbours
    dsm = np.full(ny * nx, -np.inf)
    keep = ~noise
    np.maximum.at(dsm, flat[keep], xyz[keep, 2])
    dsm = dsm.reshape(shape)
    has = np.isfinite(dsm)
    if (~has).any():
        d, (iy, ix) = ndimage.distance_transform_edt(~has, return_indices=True)
        dsm = np.where(has, dsm, dsm[iy, ix])
        valid = d <= 3   # fill gaps up to 1.5 m
    else:
        valid = has
    ndsm = dsm - dtm
    elev = valid & (ndsm >= P["min_height"])

    # --- cues --------------------------------------------------------------------------
    pl, q, nzc, cover = gated_surface_fits(dsm, valid, cell, P["gate"])
    # sensor noise from bare ground (roads, lawns): noisier surveys get looser 'flat' limits
    # (smoothest of: bare ground, or the flattest tenth of elevated surfaces; rough lawns or
    # rocky ground alone would overstate it)
    g = valid & (ndsm < 0.3) & np.isfinite(pl)
    e = elev & np.isfinite(pl)
    cands = []
    if g.sum() > 100: cands.append(np.percentile(pl[g], 25))
    if e.sum() > 100: cands.append(np.percentile(pl[e], 10))
    noise = float(min(cands)) if cands else 0.01
    f = min(max(1.0, noise / P["ref_noise"]), P["max_noise_factor"])
    if f > 1.0:
        for k in ("plane_rms", "quad_rms", "sigma3"):
            lo, hi, w = P[k]
            P[k] = (lo * f, max(hi, lo * f * 2.5), w)
        P["facet_plane_rms"] *= f; P["facet_quad_rms"] *= f; P["planar_keep_sigma3"] *= f
    log(f"cell={cell} m, ground noise={noise:.3f} m, flatness limits x{f:.2f}")
    vf = voxel_shape_features(xyz[keep])
    pf = {k: np.full(len(xyz), np.nan) for k in vf}
    for k in vf:
        pf[k][keep] = vf[k]
    up = keep & (hag >= P["min_height"])
    # cell medians of point-level cues (elevated points only)
    def cell_median(v, mask, idx_override=None):
        out = np.full(ny * nx, np.nan)
        idx = flat[mask] if idx_override is None else idx_override; vals = v[mask]
        o = np.lexsort((vals, idx)); idx, vals = idx[o], vals[o]
        u, st, cnt = np.unique(idx, return_index=True, return_counts=True)
        out[u] = vals[st + cnt // 2]
        return out.reshape(shape)
    top_at_pt = dsm.ravel()[flat]
    skin = up & (top_at_pt - xyz[:, 2] <= P["skin"])
    vs = voxel_shape_features(xyz[skin])
    s3c = cell_median(vs["sigma3"], np.ones(skin.sum(), bool), idx_override=flat[skin])
    scc = cell_median(vs["scatter"], np.ones(skin.sum(), bool), idx_override=flat[skin])

    cues = {
        "plane_rms": pl, "quad_rms": q, "sigma3": s3c, "scatter": scc,
    }
    if use_echo:
        cnt_up = np.bincount(flat[up], minlength=ny * nx).reshape(shape).astype(float)
        mr = np.bincount(flat[up & (nr > 1)], minlength=ny * nx).reshape(shape)
        under = up & (top_at_pt - xyz[:, 2] > 1.0)
        pen = np.bincount(flat[under], minlength=ny * nx).reshape(shape)
        k3 = np.ones((3, 3))
        csum = ndimage.convolve(cnt_up, k3, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            cues["multi_ret"] = ndimage.convolve(mr.astype(float), k3, mode="constant") / csum
            cues["penetr"] = ndimage.convolve(pen.astype(float), k3, mode="constant") / csum
        cues["multi_ret"][csum < 3] = np.nan
        cues["penetr"][csum < 3] = np.nan

    num = np.zeros(shape); den = np.zeros(shape)
    step = cover < P["edge_cover"]
    for name, v in cues.items():
        lo, hi, w = P[name]
        ok = np.isfinite(v)
        wmap = np.full(shape, float(w))
        if name not in ("plane_rms", "quad_rms"):
            wmap[step] *= P["edge_weight"]
        num[ok] += wmap[ok] * smoothstep(v[ok], lo, hi)
        den[ok] += wmap[ok]
    with np.errstate(invalid="ignore", divide="ignore"):
        ev = num / den
    ev[~elev | (den == 0)] = 0.0
    # smooth evidence inside elevated areas only (normalised convolution)
    m = elev.astype(float)
    evs = ndimage.gaussian_filter(ev * m, P["smooth_sigma"]) / np.maximum(
        ndimage.gaussian_filter(m, P["smooth_sigma"]), 1e-6)
    evs[~elev] = 0

    # --- protected roof facets (flat or smoothly curved, any tilt) -----------------------
    smooth = elev & (pl <= P["facet_plane_rms"]) | elev & (q <= P["facet_quad_rms"])
    smooth &= np.isfinite(q)
    # connect smooth cells that join without a height step
    lab, nlab = ndimage.label(smooth)
    # split labels at steps: drop links where neighbour heights differ > facet_max_dz
    dzx = np.abs(np.diff(dsm, axis=1)) > P["facet_max_dz"]
    dzy = np.abs(np.diff(dsm, axis=0)) > P["facet_max_dz"]
    sm2 = smooth.copy()
    sm2[:, 1:] &= ~(dzx & smooth[:, :-1])   # crude: break at steps
    sm2[1:, :] &= ~(dzy & smooth[:-1, :])
    flab, nf = ndimage.label(sm2)
    farea = np.bincount(flab.ravel(), minlength=nf + 1) * cell * cell
    facet = (flab > 0) & (farea[flab] >= P["facet_min_area"])

    # --- crowns ------------------------------------------------------------------------
    core = elev & (evs >= P["p_tree"]) & ~facet
    clab, nc = ndimage.label(core)
    carea = np.bincount(clab.ravel(), minlength=nc + 1) * cell * cell
    # wire / thin-line check on crown blobs: elongated and narrow -> not a crown
    keepc = carea >= P["min_crown_area"]
    keepc[0] = False
    if nc:
        objs = ndimage.find_objects(clab)
        for i, sl in enumerate(objs, start=1):
            if not keepc[i] or sl is None:
                continue
            yy, xx = np.nonzero(clab[sl] == i)
            if carea[i] < P["equip_max_area"]:
                sl2 = tuple(slice(max(a.start - 2, 0), a.stop + 2) for a in sl)
                b = clab[sl2] == i
                ring = ndimage.binary_dilation(b, iterations=2) & ~b
                enclosed = (facet[sl2][ring]).mean() if ring.any() else 0.0
                echo_ok = False
                if use_echo:
                    mrv = cues["multi_ret"][sl2][b]
                    echo_ok = np.nanmedian(mrv) >= P["equip_echo"] if np.isfinite(mrv).any() else False
                if enclosed >= P["roof_enclosed"] and not echo_ok:
                    keepc[i] = False
                    continue
            if len(yy) >= 3:
                ev2 = np.linalg.eigvalsh(np.cov(np.c_[xx, yy].T) + 1e-9 * np.eye(2))
                width = 4 * np.sqrt(ev2[0]) * cell
                elong = np.sqrt(ev2[1] / max(ev2[0], 1e-9))
                if elong > 8 and width < 1.5:        # wire or cable line
                    keepc[i] = False
                    continue
                thick = ndimage.distance_transform_edt(np.pad(clab[sl] == i, 1)).max() * cell
                if thick <= P["rim_max_half_width"]:
                    # thin band (strip or ring) hugging a roof: a parapet or roof rim
                    sl2 = tuple(slice(max(a.start - 3, 0), a.stop + 3) for a in sl)
                    b = clab[sl2] == i
                    ring = ndimage.binary_dilation(b, iterations=3) & ~b
                    if ring.any() and facet[sl2][ring].mean() >= P["rim_strip_facet"]:
                        keepc[i] = False
                        continue
                if elong > 3 and width < P["rim_strip_width"]:
                    # long narrow strip hugging a roof facet: a parapet or roof rim
                    sl2 = tuple(slice(max(a.start - 3, 0), a.stop + 3) for a in sl)
                    b = clab[sl2] == i
                    ring = ndimage.binary_dilation(b, iterations=3) & ~b
                    if ring.any() and facet[sl2][ring].mean() >= P["rim_strip_facet"]:
                        keepc[i] = False
    crown = keepc[clab]
    # grow into the crown rim with weaker evidence (fixes red crown edges)
    for _ in range(P["edge_grow"]):
        grown = ndimage.binary_dilation(crown) & elev & ~facet & (evs >= P["p_edge"])
        if not (grown & ~crown).any():
            break
        crown |= grown

    # --- back to points ------------------------------------------------------------------
    in_crown = crown.ravel()[flat] & (hag >= P["min_height"]) & keep
    wire = (pf["linearity"] >= P["wire_linearity"]) & (pf["sigma3"] < 0.05)
    # crown rim: judge single points by their own shape (and echo), never on a roof facet
    rim = ndimage.binary_dilation(crown, iterations=P["rim_width"]) & ~crown & ~facet
    pnum = smoothstep(pf["sigma3"], *P["sigma3"][:2]) + smoothstep(pf["scatter"], *P["scatter"][:2])
    pden = 2.0
    if use_echo:
        pnum = pnum + (nr > 1); pden += 1
    pev = np.nan_to_num(pnum / pden)
    in_crown |= rim.ravel()[flat] & (hag >= P["min_height"]) & keep & (pev >= P["point_p"])
    out = cls.copy()
    moved_to_veg = np.zeros(len(xyz), bool); moved_to_bld = np.zeros(len(xyz), bool)
    if mode == "standalone":
        tgt = keep & (hag >= P["min_height"]) & ~np.isin(cls, ground_codes)
        out[tgt] = building_class
        out[tgt & in_crown & ~wire] = veg_class
    else:
        can_flip = np.isin(cls, (building_class, unclassified_class))
        thin_on_roof = (cls == building_class) & (pf["sigma3"] <= P["planar_keep_sigma3"]) & \
            facet.ravel()[flat] & (pf["npts"] >= P["min_nbrs"])
        # a roof under an overhanging crown: last return, > 1 m below the top, locally thin
        depth = top_at_pt - xyz[:, 2]
        last = (rn == nr) if (rn is not None and nr is not None) else np.ones(len(xyz), bool)
        enough = pf["npts"] >= P["min_nbrs"]
        under_roof = (cls == building_class) & last & (depth > 1.0) & enough & \
            (pf["sigma3"] <= 2 * P["planar_keep_sigma3"]) & (pf["scatter"] <= 0.02)
        # overruling the classifier needs more than the crown map: strong cell evidence,
        # or the point's own shape/echo says tree
        # inside a crown's core, the crown as a whole must be convincing (median evidence);
        # in the grown rim, each cell or point must be
        core_lab, _ = ndimage.label(core & crown)
        if core_lab.max():
            bm = ndimage.median(ev, core_lab, np.arange(core_lab.max() + 1))
            bm = np.asarray(bm); bm[0] = 0
            core_ok = (core_lab > 0) & (bm[core_lab] >= P["p_flip"]) & (ev >= P["p_core_min"])
        else:
            core_ok = np.zeros(shape, bool)
        strong = core_ok.ravel()[flat] | (evs.ravel()[flat] >= P["p_flip"]) | (pev >= P["point_flip"])
        gate = P["seed_gate"]
        if gate == "auto":
            gate = not use_echo
        released_pt = np.ones(len(xyz), bool); seeds_n = 0; seedmap = None; ring_rejected = 0
        if gate:
            k = max(3, int(round(P["seed_open"] / cell)) | 1)
            sc = ndimage.binary_opening(core & crown, structure=np.ones((k, k)))
            slab, ns = ndimage.label(sc)
            ok = np.zeros(ns + 1, bool)
            if ns:
                ids = np.arange(ns + 1)
                sarea = np.bincount(slab.ravel(), minlength=ns + 1) * cell * cell
                snz = np.asarray(ndimage.median(np.abs(np.nan_to_num(nzc, nan=1.0)), slab, ids))
                sev = np.asarray(ndimage.median(ev, slab, ids))
                ok = (sarea >= P["seed_area"]) & (snz <= P["seed_nz"]) & (sev >= P["seed_ev"])
                ok[0] = False
            seeds_n = int(ok.sum()); seedmap = np.where(ok[slab], slab, -np.where(slab > 0, slab, 0))
            glab, ng = ndimage.label(crown)
            rel_ids = np.unique(glab[ok[slab]])
            rel_ids = rel_ids[rel_ids > 0]
            # roof-underneath test: a released crown whose surrounding ring is mostly an
            # elevated roof facet sits ON a roof (rooftop room, tank, dome) -> not a tree
            if P["seed_ring_facet"] < 1.0 and len(rel_ids):
                rr = max(1, int(round(P["seed_ring"] / cell)))
                objs = ndimage.find_objects(glab)
                keep_ids = []
                for gid in rel_ids:
                    sl = objs[gid - 1]
                    sl2 = tuple(slice(max(0, a.start - rr - 1), a.stop + rr + 1) for a in sl)
                    m = glab[sl2] == gid
                    ring = ndimage.binary_dilation(m, iterations=rr) & ~ndimage.binary_dilation(m) & valid[sl2]
                    share = (facet[sl2] & elev[sl2])[ring].mean() if ring.any() else 0.0
                    if P.get("debug_ring"):
                        log("ring", int(gid), round(float(share), 2), int(m.sum()))
                    if share < P["seed_ring_facet"]:
                        keep_ids.append(gid)
                ring_rejected = len(rel_ids) - len(keep_ids)
                rel_ids = np.array(keep_ids, int)
            rel = np.isin(glab, rel_ids[rel_ids > 0])
            if P["seed_reach"] > 0:
                # release only the part of a crown within seed_reach (m) of its seed, walking
                # inside the crown: stops a true crown from carrying the roof it touches
                srel = (slab > 0) & ok[slab] & rel
                reach = ndimage.binary_dilation(srel, iterations=max(1, int(round(P["seed_reach"] / cell))), mask=rel)
                rel = reach
            rel_rim = ndimage.binary_dilation(rel, iterations=P["rim_width"]) & ~rel
            released_pt = (rel | rel_rim).ravel()[flat]
            if P["uncl_mode"] == "seed":
                ucl_ok = released_pt
            elif P["uncl_mode"] == "away":
                roofish = ndimage.binary_dilation(facet, iterations=2)
                touch = np.zeros(ng + 1, bool); touch[np.unique(glab[roofish])] = True
                away = (glab > 0) & ~touch[glab]
                ucl_ok = released_pt | (away | ndimage.binary_dilation(away, iterations=P["rim_width"])).ravel()[flat]
            else:
                ucl_ok = np.ones(len(xyz), bool)
            released_pt = np.where(cls == unclassified_class, ucl_ok, released_pt)
        moved_to_veg = can_flip & in_crown & ~wire & ~thin_on_roof & ~under_roof & strong & released_pt
        out[moved_to_veg] = veg_class
        # vegetation lying on a big protected facet with no echo/roughness -> back to building
        if P.get("veg_to_building", True):
            on_facet = np.isin(cls, (3, 4, 5)) & facet.ravel()[flat] & (hag >= P["min_height"]) & \
                (pf["sigma3"] <= P["planar_keep_sigma3"]) & (evs.ravel()[flat] < 0.2)
            moved_to_bld = on_facet
            out[moved_to_bld] = building_class
    if mode == "standalone":
        seeds_n = None
    info = dict(sensor=sensor, echo=bool(use_echo), cell=cell, noise=round(noise, 3), seconds=round(time.time() - t0, 1),
                crowns=int(keepc.sum()), crown_area_m2=float(crown.sum() * cell * cell),
                facet_area_m2=float(facet.sum() * cell * cell),
                moved_to_vegetation=int(moved_to_veg.sum()),
                seeds=int(seeds_n) if mode != "standalone" else None,
                ring_rejected=int(ring_rejected) if mode != "standalone" else None,
                moved_to_building=int(moved_to_bld.sum()))
    rasters = dict(seed=seedmap if mode != 'standalone' and seedmap is not None else np.zeros(shape), nz=nzc, dsm=dsm, ndsm=ndsm, evidence=evs, crown=crown, facet=facet, origin=origin,
                   cell=cell, **{f"cue_{k}": v for k, v in cues.items()})
    return out, info, rasters




# --------------------------------------------------------------------------------------
# Pipeline glue: tiles with a halo (the rasters above are dense, a 60 M point cloud would not fit),
# then the spot fill.
# --------------------------------------------------------------------------------------
def _has_echoes(ctx):
    nr = ctx.number_of_returns
    return nr is not None and len(nr) == ctx.n and float(np.mean(nr > 1)) > 0.02


def tree_objects(xyz, cls, softg, cfg):
    """Roof shield + whole-crown decisions on one tile (drone data).

    Roof shield: smooth 1.5 m facets (plane RMS <= roof_rms) inside buildings, closed by close_m and with
    interior holes up to hole_m2 filled, never grown outward: rooftop clutter inside it is locked.
    Tree objects: watershed basins of the smoothed height model outside the shield; a basin is a crown when
    it is rough at 1.5 m (median plane RMS >= b_pl1), its surface directions vary (median D >= b_D), it holds
    few smooth facet cells and (with colour) some mildly green points. Building and unclassified points
    2 m or more above ground in crown basins become high vegetation; next to the shield only rougher crowns.
    """
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    cell = float(cfg["cell"])
    org = xyz[:, :2].min(0) - cell
    ij = np.floor((xyz[:, :2] - org) / cell).astype(np.int64)
    nx, ny = int(ij[:, 0].max()) + 2, int(ij[:, 1].max()) + 2
    fl = ij[:, 1] * nx + ij[:, 0]
    dsm = np.full(ny * nx, -np.inf)
    np.maximum.at(dsm, fl, xyz[:, 2])
    dsm = dsm.reshape(ny, nx)
    has = np.isfinite(dsm)
    dd, (iy, ix) = ndimage.distance_transform_edt(~has, return_indices=True)
    dsm = np.where(has, dsm, dsm[iy, ix])
    valid = dd <= 3
    dtm_at, dtm = ground_model(xyz, cls, (2,), cell, org, (ny, nx))
    ndsm = dsm - dtm
    hag = xyz[:, 2] - dtm_at(xyz[:, :2])
    pl1, _, _, _ = gated_surface_fits(dsm, valid, cell, 1.5, half=1)
    gy, gx = np.gradient(dsm, cell)
    nn = np.sqrt(gx ** 2 + gy ** 2 + 1)
    D = 1 - np.sqrt(sum(ndimage.uniform_filter(c, 3) ** 2 for c in (-gx / nn, -gy / nn, 1 / nn)))
    elev = valid & (ndsm >= cfg["min_hag"])
    nb = np.bincount(fl[cls == 6], minlength=nx * ny).reshape(ny, nx)
    nv = np.bincount(fl[np.isin(cls, (3, 4, 5))], minlength=nx * ny).reshape(ny, nx)
    bldg = (nb > 0) & (nb >= nv)
    roofc = elev & (np.nan_to_num(pl1, nan=1.0) <= cfg["roof_rms"])
    R = roofc & ndimage.binary_dilation(bldg)
    r = max(1, int(round(cfg["close_m"] / cell)))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    lock = ndimage.binary_closing(R, structure=disk)
    holes = ndimage.binary_fill_holes(lock) & ~lock
    hl, nh = ndimage.label(holes)
    if nh:
        ha = np.bincount(hl.ravel()) * cell * cell
        lock |= (hl > 0) & (ha[hl] <= cfg["hole_m2"])
    lock &= ndimage.binary_dilation(bldg) | R
    band = ndimage.binary_dilation(lock, iterations=max(1, int(round(cfg["band_m"] / cell)))) & ~lock
    mask = elev & ~lock
    info = {"locked_m2": float(lock.sum() * cell * cell), "basins": 0, "crowns": 0, "to_veg": 0}
    if not mask.any():
        return cls, info
    chm = ndimage.gaussian_filter(np.where(elev, ndsm, 0.0), cfg["sigma_m"] / cell)
    pk = peak_local_max(np.where(mask, chm, 0), min_distance=max(1, int(round(cfg["peak_m"] / cell))),
                        labels=mask.astype(int), exclude_border=False)
    if len(pk) == 0:
        return cls, info
    mk = np.zeros(chm.shape, np.int32)
    mk[pk[:, 0], pk[:, 1]] = np.arange(1, len(pk) + 1)
    bas = watershed(-chm, mk, mask=mask)
    nbas = int(bas.max())
    ids = np.arange(nbas + 1)
    area = np.bincount(bas.ravel(), minlength=nbas + 1) * cell * cell
    med1 = np.asarray(ndimage.median(np.nan_to_num(pl1, nan=0.0), bas, ids))
    medD = np.asarray(ndimage.median(np.nan_to_num(D, nan=0.0), bas, ids))
    rshare = np.bincount(bas.ravel(), weights=roofc.ravel().astype(float), minlength=nbas + 1) / \
        np.maximum(area / cell / cell, 1)
    pb = bas.ravel()[fl]
    up = hag >= cfg["min_hag"]
    # a crown needs a body away from the roofs: basins living only in the border band are roof edges/parapets
    core_area = np.bincount(bas.ravel(), weights=(~band).ravel().astype(float), minlength=nbas + 1) * cell * cell
    crown = (area >= cfg["min_area"]) & (core_area >= cfg["min_core_m2"]) & (med1 >= cfg["b_pl1"]) & \
        (medD >= cfg["b_D"]) & (rshare <= cfg["b_roofshare"])
    if softg is not None:
        gsh = np.bincount(pb[up], weights=softg[up].astype(float), minlength=nbas + 1) / \
            np.maximum(np.bincount(pb[up], minlength=nbas + 1), 1)
        crown &= gsh >= cfg["b_green"]
    crown[0] = False
    inband = band.ravel()[fl]
    flip = crown[pb] & up & np.isin(cls, (6, 1)) & (~inband | (med1[pb] >= cfg["band_pl1"]))
    out = cls.copy()
    out[flip] = 5
    info.update(basins=nbas, crowns=int(crown.sum()), to_veg=int(flip.sum()))
    return out, info


def _tile_job(xyz, cls, idx, core, params, softg=None, tcfg=None):
    try:
        out, info, _ = run(xyz[idx], cls[idx], None, None, mode="referee", sensor="photo",
                           params=params, log=lambda *a, **k: None)
        if tcfg and tcfg.get("enabled"):
            out, ti = tree_objects(xyz[idx], out, None if softg is None else softg[idx], tcfg)
            info["tree_objects"] = ti
    except ValueError:            # tile without ground
        return None
    return idx[core], out[core], info


def crown_fill(ctx, cls):
    cfg = C.CROWN_CHECK
    rep = {"enabled": bool(cfg.get("enabled")), "ran": False}
    ctx.reports["crown_check"] = rep
    if not cfg.get("enabled"):
        return cls
    if _has_echoes(ctx) and not cfg.get("with_echoes", False):
        rep["skipped"] = "laser echoes present"
        return cls
    t0 = time.time()
    from sptin_v4.parallel import pmap
    xyz = ctx.xyz
    params = dict(cfg.get("params", {}))
    params.setdefault("veg_to_building", False)
    params.setdefault("seed_gate", True)
    tile, halo = float(cfg["tile_m"]), float(cfg["halo_m"])
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    tx = np.floor((xyz[:, 0] - x0) / tile).astype(np.int64)
    ty = np.floor((xyz[:, 1] - y0) / tile).astype(np.int64)
    tcfg = dict(cfg.get("tree_objects", {}))
    softg = None
    if tcfg.get("enabled") and ctx.rgb is not None:
        from sptin_v4.vegetation.veg_engine import soft_green
        softg = soft_green(ctx)
    flip_cls = np.isin(cls, (6, 1))
    nty = int(ty.max()) + 1
    tiles = np.unique((tx * nty + ty)[flip_cls])

    def job(t):
        i, j = divmod(int(t), nty)
        lo_x, lo_y = x0 + i * tile - halo, y0 + j * tile - halo
        sel = np.flatnonzero((xyz[:, 0] >= lo_x) & (xyz[:, 0] < lo_x + tile + 2 * halo) &
                             (xyz[:, 1] >= lo_y) & (xyz[:, 1] < lo_y + tile + 2 * halo))
        core = (tx[sel] == i) & (ty[sel] == j)
        return _tile_job(xyz, cls, sel, core, params, softg, tcfg)

    jobs = list(tiles)
    res = pmap(job, jobs)
    out = cls.copy()
    seeds = 0
    tob = {"crowns": 0, "to_veg": 0}
    for r in res:
        if r is None:
            continue
        ii, oc, info = r
        out[ii] = oc
        seeds += int(info.get("seeds") or 0)
        for k in tob:
            tob[k] += int(info.get("tree_objects", {}).get(k, 0))
    to_veg = (out == 5) & (cls != 5)
    rep["tree_objects"] = tob if tcfg.get("enabled") else "off"
    rep.update(ran=True, tiles=len(jobs), seeds=seeds,
               building_to_veg=int((to_veg & (cls == 6)).sum()),
               unclassified_to_veg=int((to_veg & (cls == 1)).sum()))
    if cfg.get("spot_fill", True):
        out, n = fill_enclosed_spots(xyz, out, cfg)
        rep["spots_to_veg"] = n
    from sptin_v4.vegetation.veg_engine import spt_sure_building
    from sptin_v4.building.grey_blocks import in_grey_block
    sure = (spt_sure_building(ctx) | in_grey_block(ctx)) & np.isin(cls, (6, 1)) & (out != cls)
    if sure.any():                      # SPT proven on trees here and leaning building: leave these alone
        out[sure] = cls[sure]
    rep["kept_by_spt"] = int(sure.sum())
    from sptin_v4.building.flat_roofs import claim_house_rim, keep_flat_roofs
    out = claim_house_rim(ctx, keep_flat_roofs(ctx, cls, out))
    rep["spt_tree_trust"] = ctx.reports.get("spt_tree_trust")
    rep["seconds"] = round(time.time() - t0, 1)
    logger.info("crown check: %s", rep)
    return out


def fill_enclosed_spots(xyz, cls, cfg):
    """Building patches of at most spot_max_m2 whose 1 m ring is mostly vegetation become vegetation."""
    cell = float(cfg.get("spot_cell", 0.5))
    ix = np.floor((xyz[:, 0] - xyz[:, 0].min()) / cell).astype(np.int64)
    iy = np.floor((xyz[:, 1] - xyz[:, 1].min()) / cell).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    fl = iy * nx + ix
    nb = np.bincount(fl[cls == 6], minlength=nx * ny).reshape(ny, nx)
    nv = np.bincount(fl[np.isin(cls, (4, 5))], minlength=nx * ny).reshape(ny, nx)
    bmask = (nb > 0) & (nb >= nv)
    vmask = nv > nb
    lab, n = ndimage.label(bmask, structure=np.ones((3, 3)))
    if n == 0:
        return cls, 0
    area = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell
    ring_w = max(1, int(round(float(cfg.get("spot_ring_m", 1.0)) / cell)))
    flip = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or area[i] > cfg["spot_max_m2"]:
            continue
        sl2 = tuple(slice(max(s.start - ring_w, 0), s.stop + ring_w) for s in sl)
        m = lab[sl2] == i
        ring = ndimage.binary_dilation(m, iterations=ring_w) & ~m
        if ring.any() and vmask[sl2][ring].mean() >= cfg["spot_ring_veg"]:
            flip[i] = True
    pt = flip[lab.ravel()[fl]] & (cls == 6)
    out = cls.copy()
    out[pt] = 5
    return out, int(pt.sum())
