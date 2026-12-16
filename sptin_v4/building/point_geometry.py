"""Point-level (3D) geometry tests per building candidate.

The raster voters only see the top surface (DSM). Here we look at the actual 3D points of each
candidate, which separates roofs from trimmed hedges / shrubs / trees much better:

* ``pt_planar_frac``  - share of the candidate's top points that sit on a locally flat surface
  (small residual of a local plane fit). Roofs: high. Vegetation: low (points spread in depth).
* ``pt_normal_disp``  - median angle (deg) between each top point's normal and the mean normal of
  its ~1.5 m neighbourhood. Roof facets: a few degrees. Vegetation: tens of degrees, even when the
  DSM looks smooth (trimmed hedge).
* ``pt_wall_frac``    - share of the outline that has near-vertical points (walls) right under it.
  Positive evidence only: photogrammetry often has no walls, so its absence must not count against.

Everything is numpy/scipy (CPU). Neighbourhood sizes adapt to point spacing.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def _run_chunks(fn, m: int, chunk: int) -> None:
    """Call fn((start, end)) for every chunk of range(m) on all cores (numpy/scipy release the GIL).
    Each chunk writes its own slice, so the result does not depend on the number of cores."""
    from concurrent.futures import ThreadPoolExecutor
    import os
    chunks = [(s, min(s + chunk, m)) for s in range(0, m, chunk)]
    if len(chunks) <= 1:
        for c in chunks:
            fn(c)
        return
    with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1)) as ex:
        list(ex.map(fn, chunks))


def local_pca(pts: np.ndarray, query: np.ndarray, k: int, r: float, chunk: int = 200_000):
    """Plane fit on each query point's k nearest neighbours (within r).

    Returns (resid (M,), normal (M,3) with nz >= 0, nnb (M,)): resid = sqrt of the smallest
    covariance eigenvalue (m), i.e. the RMS distance of the neighbours to their best plane.
    """
    tree = cKDTree(pts)
    m = len(query)
    resid = np.full(m, np.nan, np.float32)
    normal = np.full((m, 3), np.nan, np.float32)
    nnb = np.zeros(m, np.int16)
    def work(se):
        s, e = se
        d, idx = tree.query(query[s:e], k=k, distance_upper_bound=r)
        ok = np.isfinite(d)                                   # (b,k)
        idx = np.where(ok, idx, 0)
        nb = pts[idx].astype(np.float64)                      # (b,k,3)
        w = ok[..., None].astype(np.float64)
        cnt = w.sum(1)                                        # (b,1)
        mean = (nb * w).sum(1) / np.maximum(cnt, 1)
        dlt = (nb - mean[:, None, :]) * w
        cov = np.einsum("bki,bkj->bij", dlt, dlt) / np.maximum(cnt, 1)[:, :, None]
        val, vec = np.linalg.eigh(cov)                        # ascending
        nvec = vec[:, :, 0]
        nvec = np.where(nvec[:, 2:3] < 0, -nvec, nvec)
        good = cnt[:, 0] >= 5
        resid[s:e] = np.where(good, np.sqrt(np.maximum(val[:, 0], 0.0)), np.nan)
        normal[s:e] = np.where(good[:, None], nvec, np.nan)
        nnb[s:e] = cnt[:, 0].astype(np.int16)

    _run_chunks(work, m, min(chunk, 50_000))
    return resid, normal, nnb


def patch_inlier_ratio(pts: np.ndarray, query: np.ndarray, k: int, r: float, tol: float,
                       chunk: int = 50_000) -> np.ndarray:
    """Share of the points within r of each query point that lie within tol of one robust plane.

    Facet-scale flatness: a plane is fitted to the ~1.5 m patch, refitted on its inliers (|d| < 2 tol),
    and the inlier share is returned. Roof facets: ~1. Vegetation: points spread in depth -> low.
    NaN where fewer than 10 points are in the patch.
    """
    tree = cKDTree(pts)
    out = np.full(len(query), np.nan, np.float32)
    def work(se):
        s, e = se
        d, idx = tree.query(query[s:e], k=k, distance_upper_bound=r)
        ok = np.isfinite(d)
        nb = pts[np.where(ok, idx, 0)].astype(np.float64)
        w = ok.astype(np.float64)
        dist = None
        for _ in range(2):
            cnt = np.maximum(w.sum(1), 1.0)
            c = (nb * w[..., None]).sum(1) / cnt[:, None]
            dl = (nb - c[:, None]) * w[..., None]
            cov = np.einsum("bki,bkj->bij", dl, dl) / cnt[:, None, None]
            nrm = np.linalg.eigh(cov)[1][:, :, 0]
            dist = np.abs(((nb - c[:, None]) * nrm[:, None]).sum(2))
            w = w * (dist < 2.0 * tol)
        n_ok = ok.sum(1)
        inl = ((dist < tol) & ok).sum(1) / np.maximum(n_ok, 1)
        out[s:e] = np.where(n_ok >= 10, inl, np.nan)

    _run_chunks(work, len(query), min(chunk, 20_000))
    return out


def point_geometry_by_candidate(ctx: PipelineContext, n_cand: int) -> pd.DataFrame:
    """Per-candidate point-level measures (index 1..n_cand). NaN where a candidate has too few points."""
    lab = ctx.rasters["cand_label"]
    res = ctx.grid.res
    mod = ctx.modality
    G = C.PT_GEOM
    out = pd.DataFrame(index=pd.Index(np.arange(1, n_cand + 1), name="cand_id"),
                       columns=["pt_planar_frac", "pt_normal_disp", "pt_wall_frac", "pt_n_top"], dtype=np.float64)
    if n_cand == 0:
        return out

    xyz = ctx.xyz
    hag = ctx.hag
    cell = ctx.cell                                           # flat raster index per point (-1 outside)
    flat = lab.ravel()
    valid = cell >= 0
    pid = np.zeros(ctx.n, np.int32)
    pid[valid] = flat[cell[valid]]

    # point spacing -> neighbourhood radius
    density = float(ctx.reports.get("density_pts_m2", 20.0))
    spacing = 1.0 / np.sqrt(max(density, 1e-3))
    r_fit = float(np.clip(G["fit_r_spacings"] * spacing, G["fit_r_min"], G["fit_r_max"]))
    r_disp = float(G["disp_r_m"][mod])

    # --- top points of every candidate: non-ground, above the candidate floor, near the DSM top
    dsm = ctx.rasters["dsm"].ravel()
    in_cand = (pid > 0) & ~ctx.is_ground & (hag >= C.CAND_MIN_HAG)
    top = in_cand & (xyz[:, 2] >= dsm[np.where(valid, cell, 0)] - G["top_band_m"])
    t_idx = np.flatnonzero(top)
    if t_idx.size == 0:
        return out
    pts_all = xyz[(~ctx.is_ground) & (hag >= 0.3)]
    resid, nrm, _ = local_pca(pts_all, xyz[t_idx], G["fit_k"], r_fit)

    tid = pid[t_idx]
    # facet-scale flatness on a thinned set of top points (every ~0.25 m is plenty)
    step = max(1, int(round(density * G["patch_query_spacing_m"] ** 2)))
    q = t_idx[::step]
    qid = pid[q]
    pr = float(G["patch_r_m"][mod])
    kk = int(np.clip(density * np.pi * pr * pr * 1.5, 40, 256))
    inl = patch_inlier_ratio(pts_all, xyz[q], kk, pr, float(G["patch_tol_m"][mod]))
    ok = np.isfinite(inl)
    flat_pt = (inl[ok] >= G["patch_min_inlier"]).astype(np.float64)
    cnt = np.bincount(qid[ok], minlength=n_cand + 1)
    pf = np.bincount(qid[ok], weights=flat_pt, minlength=n_cand + 1) / np.maximum(cnt, 1)
    out["pt_n_top"] = np.bincount(tid, minlength=n_cand + 1)[1:]
    out["pt_planar_frac"] = np.where(cnt[1:] >= G["min_patches"], pf[1:], np.nan)
    if G.get("multiscale", False):
        # the same test on ~2.5 m patches with a looser tolerance: corrugated sheets, tiles and rubble are
        # rough at 0.75-1 m but one plane at 2.5 m; rounded crowns and bushes stay curved at 2.5 m.
        # A roof needs to be flat at one of the two scales.
        prl = float(G["patch_large_r_m"])
        kkl = int(np.clip(density * np.pi * prl * prl * 1.5, 60, 400))
        stepl = max(1, int(round(density * G["patch_large_query_spacing_m"] ** 2)))
        ql = t_idx[::stepl]
        qidl = pid[ql]
        inll = patch_inlier_ratio(pts_all, xyz[ql], kkl, prl, float(G["patch_large_tol_m"][mod]))
        okl = np.isfinite(inll)
        cntl = np.bincount(qidl[okl], minlength=n_cand + 1)
        pfl = np.bincount(qidl[okl], weights=(inll[okl] >= G["patch_min_inlier"]).astype(np.float64),
                          minlength=n_cand + 1) / np.maximum(cntl, 1)
        large = np.where(cntl[1:] >= G["min_patches"], pfl[1:], np.nan)
        out["pt_planar_frac_small"] = out["pt_planar_frac"]
        out["pt_planar_frac_large"] = large
        out["pt_planar_frac"] = np.fmax(out["pt_planar_frac"].to_numpy(np.float64), large)

    # --- normal dispersion: angle to the mean normal of the ~r_disp neighbourhood (same candidate)
    okn = np.isfinite(nrm[:, 0])
    tp = xyz[t_idx][okn]
    tn = nrm[okn].astype(np.float64)
    tl = tid[okn]
    if len(tp) > 0:
        tree = cKDTree(tp[:, :2])
        d, nb = tree.query(tp[:, :2], k=G["disp_k"], distance_upper_bound=r_disp)
        okk = np.isfinite(d)
        nb = np.where(okk, nb, 0)
        same = okk & (tl[nb] == tl[:, None])
        mn = (tn[nb] * same[..., None]).sum(1)
        mn /= np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-9)
        ang = np.degrees(np.arccos(np.clip((mn * tn).sum(1), -1.0, 1.0)))
        ang[same.sum(1) < 5] = np.nan
        okd = np.isfinite(ang)
        disp = ndimage.median(ang[okd], tl[okd], np.arange(1, n_cand + 1)) if okd.any() else np.full(n_cand, np.nan)
        nd = np.bincount(tl[okd], minlength=n_cand + 1)[1:]
        out["pt_normal_disp"] = np.where(nd >= G["min_top_pts"], disp, np.nan)

    # --- walls: outline cells with near-vertical points below roof level just outside/at the edge
    mask = lab > 0
    ring_w = max(1, int(round(G["wall_ring_m"] / res)))
    grown = ndimage.grey_dilation(lab, size=(2 * ring_w + 1,) * 2)          # label of nearby candidate
    perim = mask & ~ndimage.binary_erosion(mask)
    ring = (grown > 0) & (~mask | perim)
    ring_lab = np.where(ring, np.where(mask, lab, grown), 0).ravel()
    rp = np.zeros(ctx.n, np.int32)
    rp[valid] = ring_lab[cell[valid]]
    hmed = ndimage.median(ctx.rasters["ndsm"], lab, np.arange(1, n_cand + 1))
    hmed_l = np.concatenate([[0.0], np.asarray(hmed, np.float64)])
    wc = (rp > 0) & ~ctx.is_ground & (hag >= G["wall_min_hag"]) & (hag <= hmed_l[rp] - 0.3)
    w_idx = np.flatnonzero(wc)
    vert_cells = np.zeros(lab.size, bool)
    if w_idx.size:
        _, wn, _ = local_pca(pts_all, xyz[w_idx], G["fit_k"], r_fit)
        isv = np.isfinite(wn[:, 2]) & (np.abs(wn[:, 2]) <= G["wall_max_nz"])
        vert_cells[cell[w_idx[isv]]] = True
    # an outline cell "has a wall" if a vertical point sits within the ring next to it
    vert_near = ndimage.binary_dilation(vert_cells.reshape(lab.shape), iterations=ring_w)
    per_lab = np.where(perim, lab, 0)
    n_per = np.bincount(per_lab.ravel(), minlength=n_cand + 1)[1:]
    n_wall = np.bincount(per_lab[vert_near].ravel(), minlength=n_cand + 1)[1:]
    out["pt_wall_frac"] = np.where(n_per > 0, n_wall / np.maximum(n_per, 1), np.nan)

    logger.info("Point geometry: %d top points, fit radius %.2f m, %d wall-candidate points",
                t_idx.size, r_fit, w_idx.size)
    return out
