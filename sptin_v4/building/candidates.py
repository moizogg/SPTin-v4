"""Building candidates: smooth raised objects found on the raster grid, with per-object measurements."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.segmentation import expand_labels

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext
from sptin_v4.grid import Grid

logger = logging.getLogger("sptin_v4")


def nanmean_by_label(r: np.ndarray, labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean of finite raster values per label (NaN where a label has none)."""
    fin = np.isfinite(r)
    s = ndimage.sum(np.where(fin, r, 0.0), labels, idx)
    c = ndimage.sum(fin.astype(np.float64), labels, idx)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def pca_axes_by_label(labels: np.ndarray, idx: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Per-label variances (m^2) of cell-centre coordinates along the major (l1) and minor (l2) axis."""
    X, Y = grid.cell_centers()
    X = X - grid.x0
    Y = Y - grid.y0
    mx, my = ndimage.mean(X, labels, idx), ndimage.mean(Y, labels, idx)
    vx = ndimage.mean(X * X, labels, idx) - mx * mx
    vy = ndimage.mean(Y * Y, labels, idx) - my * my
    cxy = ndimage.mean(X * Y, labels, idx) - mx * my
    tr, det = vx + vy, vx * vy - cxy * cxy
    disc = np.sqrt(np.maximum(tr * tr / 4.0 - det, 0.0))
    l1 = tr / 2.0 + disc
    l2 = np.maximum(tr / 2.0 - disc, grid.res * grid.res / 12.0)
    return l1, l2


def elongation_by_label(labels: np.ndarray, idx: np.ndarray, grid: Grid) -> np.ndarray:
    l1, l2 = pca_axes_by_label(labels, idx, grid)
    return np.sqrt(l1 / l2)


def _nanmedian(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def rectilinearity_by_label(labels: np.ndarray, n: int, tol_cells: float = 1.0):
    """Outline shape per object.

    Returns (rectilin, angle_deg, circ_res): length-weighted 4-fold orientation coherence 0..1 (straight
    walls at right angles ~0.6-0.9, bushes / trees ~0.1-0.5), the dominant wall direction modulo 90 deg,
    and the relative residual sigma_R / R of a circle fitted to the outline (domes, tanks, round huts
    < 0.06; NaN when the outline is too small). Independent of sensor.
    """
    from skimage.measure import approximate_polygon, find_contours

    out = np.full(n, np.nan)
    ang = np.full(n, np.nan)
    circ = np.full(n, np.nan)
    for i, sl in enumerate(ndimage.find_objects(labels, max_label=n)):
        if sl is None:
            continue
        m = np.pad(labels[sl] == i + 1, 2).astype(np.float32)
        tot, acc = 0.0, 0j
        conts = find_contours(m, 0.5)
        for c in conts:
            p = approximate_polygon(c, tolerance=tol_cells)
            v = np.diff(p, axis=0)
            seg = np.hypot(v[:, 0], v[:, 1])
            acc += (seg * np.exp(4j * np.arctan2(v[:, 0], v[:, 1]))).sum()
            tot += seg.sum()
        out[i] = abs(acc) / tot if tot > 0 else np.nan
        if tot > 0:
            ang[i] = (np.degrees(np.angle(acc)) / 4.0) % 90.0
        # circle fit (algebraic, Kasa) on the longest (outer) contour
        if conts:
            c = max(conts, key=len)
            if len(c) >= 12:
                x, y = c[:, 1], c[:, 0]
                A = np.c_[2 * x, 2 * y, np.ones_like(x)]
                b = x * x + y * y
                try:
                    (cx, cy, k), *_ = np.linalg.lstsq(A, b, rcond=None)
                    r = np.sqrt(max(k + cx * cx + cy * cy, 0.0))
                    if r > 0:
                        circ[i] = float(np.std(np.hypot(x - cx, y - cy) - r) / r)
                except np.linalg.LinAlgError:
                    pass
    return out, ang, circ


def _cells(m: float, res: float) -> int:
    return max(1, int(round(m / res)))


def find_candidates(ctx: PipelineContext) -> pd.DataFrame:
    """Find smooth raised objects and measure them.

    Stores ``ctx.rasters["cand_label"]`` (int32, 0 = none) and returns one row per candidate
    (index = candidate id from 1).
    """
    R = ctx.rasters
    res = ctx.grid.res
    mod = ctx.modality
    ndsm = R["ndsm"]
    rough = R["rough"]
    jump = R["jump"]
    elevated = ndsm >= C.CAND_MIN_HAG
    # roughness is measured on k neighbours of a voxel-thinned cloud; on thinner files the voxel (and so
    # the neighbourhood) is bigger and flat roofs read rougher: loosen the limit in proportion, never tighten
    vox = float(ctx.reports.get("rough_voxel_m") or C.CAND_ROUGH_REF_VOXEL_M[mod])
    rough_max = C.CAND_SMOOTH_MAX_ROUGH[mod] * max(1.0, vox / C.CAND_ROUGH_REF_VOXEL_M[mod])
    ctx.reports["cand_smooth_max_rough"] = round(rough_max, 4)
    smooth = np.nan_to_num(rough, nan=np.inf) <= rough_max
    seed = elevated & smooth & (jump < C.CAND_SPLIT_JUMP_M)
    seed = ndimage.binary_opening(seed, structure=np.ones((2, 2), bool))

    labels, n = ndimage.label(seed, structure=np.ones((3, 3), int))
    # Step 2b: grow back to the walls (seeding leaves out the rough cells right next to walls)
    labels = expand_labels(labels, distance=_cells(C.CAND_GROW_M, res))
    labels[~elevated] = 0

    # Step 3: size filter + renumber
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    keep = counts * res * res >= C.CAND_MIN_AREA_M2
    keep[0] = False
    lut = np.zeros(n + 1, dtype=np.int32)
    lut[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    labels = lut[labels]
    n = int(keep.sum())
    R["cand_label"] = labels.astype(np.int32)
    if n == 0:
        logger.info("No building candidates")
        return pd.DataFrame()

    idx = np.arange(1, n + 1)
    X, Y = ctx.grid.cell_centers()
    lab_mask = labels > 0

    # interior (for penetration): eroded mask; fallback = cells minus 1-cell perimeter; else NaN
    pen = np.nan_to_num(R["penetration"], nan=np.nan)
    interior = ndimage.binary_erosion(lab_mask, iterations=_cells(C.CAND_INTERIOR_ERODE_M, res)) & lab_mask
    inner1 = ndimage.binary_erosion(lab_mask, iterations=1) & lab_mask
    pen_int = nanmean_by_label(np.where(interior, pen, np.nan), labels, idx)
    pen_in1 = nanmean_by_label(np.where(inner1, pen, np.nan), labels, idx)
    pen_val = np.where(np.isfinite(pen_int), pen_int, pen_in1)

    # perimeter = cells whose 4-neighbour has another label
    lp = np.pad(labels, 1, mode="constant")
    perim = lab_mask & (
        (lp[1:-1, 1:-1] != lp[:-2, 1:-1]) | (lp[1:-1, 1:-1] != lp[2:, 1:-1])
        | (lp[1:-1, 1:-1] != lp[1:-1, :-2]) | (lp[1:-1, 1:-1] != lp[1:-1, 2:])
    )
    step_frac = nanmean_by_label(np.where(perim, R["step_edge"], np.nan), labels, idx)

    # flatness over ~2 m: median plane residual on cells far enough from the walls
    plane = R.get("plane_res")
    if plane is not None:
        pw = _cells(C.PLANE_WIN_M / 2.0, res)
        core = ndimage.binary_erosion(lab_mask, iterations=pw) & lab_mask
        pr_core = ndimage.labeled_comprehension(np.where(core, plane, np.nan), labels, idx, _nanmedian, np.float64, np.nan)
        pr_in1 = ndimage.labeled_comprehension(np.where(inner1, plane, np.nan), labels, idx, _nanmedian, np.float64, np.nan)
        plane_med = np.where(np.isfinite(pr_core), pr_core, pr_in1)
    else:
        plane_med = np.full(n, np.nan)

    edt = ndimage.distance_transform_edt(lab_mask)
    min_width = 2.0 * ndimage.maximum(edt, labels, idx) * res
    # share of the object within EDGE_FRAC_DIST_M of its own outline: strips (hedge rows, walls) ~1.0
    # even with a fat corner; houses 0.5-0.85 (max seen 0.85), warehouses ~0.3
    edge_frac = ndimage.mean((edt * res <= C.EDGE_FRAC_DIST_M).astype(np.float64), labels, idx)
    l1, l2 = pca_axes_by_label(labels, idx, ctx.grid)

    rect_, rect_ang, rect_circ = rectilinearity_by_label(labels, n)

    def opt(key: str) -> np.ndarray:
        return nanmean_by_label(R[key].astype(np.float64), labels, idx) if key in R else np.full(n, np.nan)

    df = pd.DataFrame(
        {
            "area_m2": np.bincount(labels.ravel(), minlength=n + 1)[1:] * res * res,
            "cx": ndimage.mean(X, labels, idx),
            "cy": ndimage.mean(Y, labels, idx),
            "height_med": ndimage.median(ndsm, labels, idx),
            "rough_med": ndimage.labeled_comprehension(rough, labels, idx, _nanmedian, np.float64, np.nan),
            "pen": pen_val,
            "plane_res_med": plane_med,
            "step_frac": step_frac,
            "min_width_m": min_width,
            "length_m": np.sqrt(12.0 * l1),
            "elongation": np.sqrt(l1 / l2),
            # area / (widest inscribed width)^2: houses 1-4, long sheds ~7, hedge rows / walls of ANY
            # shape (curved, L, loops) 10+
            "thinness": (np.bincount(labels.ravel(), minlength=n + 1)[1:] * res * res) / np.maximum(min_width, res) ** 2,
            "rectilin": rect_,
            "outline_angle": rect_ang,
            "circ_res": rect_circ,
            "edge_frac": edge_frac,
            "ndvi_mean": opt("ndvi"),
            "exg_rel_mean": opt("exg_rel"),
            "texture_rel_mean": opt("texture_rel"),
            "dales_bldg": opt("dales_building"),
            "dales_vehicle": opt("dales_vehicle"),
            "flair_bldg": opt("flair_building"),
            "map_frac": opt("map_inside") if "map_inside" in R else np.full(n, np.nan),
            "sam3_bldg": opt("sam3_building"),
        },
        index=pd.Index(idx, name="cand_id"),
    )
    if C.PT_GEOM.get("enabled", True):
        from sptin_v4.building.point_geometry import point_geometry_by_candidate
        df = df.join(point_geometry_by_candidate(ctx, n))
    logger.info("Building candidates: %d", n)
    return df
