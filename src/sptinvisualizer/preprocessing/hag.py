"""Height Above Ground (HAG) computation with explicit 3-state validity (Revision 3.1).

Handles and explicitly tracks all 6 Revision 3.1 regimes:
  1. Valid local non-degenerate Delaunay triangulation -> hag_valid = 1
  2. Degenerate Delaunay triangulation (collinear or duplicate XY ground
     neighbours) -> hag_valid = 0, hag = np.nan (NEVER valid HAG=0)
  3. Nearest-ground fallback within max_nearest_dist -> hag_valid = 2
  4. Outside global ground bounding box (when allow_extrapolation=False) ->
     hag_valid = 0, hag = np.nan (NEVER treats 0 as valid ground height)
  5. Excessive nearest-ground distance (> max_nearest_dist) ->
     hag_valid = 0, hag = np.nan
  6. DTM nodata -> hag_valid = 0, hag = np.nan
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .dtm import DTMResult

HAG_INVALID = np.uint8(0)
HAG_VALID_DELAUNAY = np.uint8(1)
HAG_VALID_NEAREST = np.uint8(2)


@dataclass
class HAGResult:
    """Height Above Ground values, 3-state validity mask, and regime diagnostics."""

    hag: np.ndarray
    hag_valid: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _deduplicate_ground_xy(
    g_pts: np.ndarray,
    xy_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deduplicate identical XY ground coordinates, taking median Z per unique XY.

    Returns ``(unique_xy, unique_z, duplicate_count)``.
    """
    if len(g_pts) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float64), 0

    quant = np.round(g_pts[:, :2] / xy_tol).astype(np.int64)
    # Lexicographical sort on quantized (x, y)
    order = np.lexsort((quant[:, 1], quant[:, 0]))
    q_sorted = quant[order]
    same_prev = np.all(q_sorted[1:] == q_sorted[:-1], axis=1)
    boundaries = np.flatnonzero(~same_prev) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(g_pts)]))

    n_unique = len(starts)
    dup_count = int(len(g_pts) - n_unique)
    if dup_count == 0:
        return g_pts[:, :2], g_pts[:, 2], 0

    unique_xy = np.empty((n_unique, 2), dtype=np.float64)
    unique_z = np.empty(n_unique, dtype=np.float64)
    for out_i, (s, e) in enumerate(zip(starts, ends)):
        idxs = order[s:e]
        unique_xy[out_i] = np.mean(g_pts[idxs, :2], axis=0)
        unique_z[out_i] = float(np.median(g_pts[idxs, 2]))

    return unique_xy, unique_z, dup_count


def _triangle_areas(xy: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Compute unsigned 2D areas for Delaunay triangles of shape (S, 3)."""
    p0 = xy[simplices[:, 0]]
    p1 = xy[simplices[:, 1]]
    p2 = xy[simplices[:, 2]]
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    return 0.5 * np.abs(cross)


def _is_globally_collinear(xy: np.ndarray, area_tol: float) -> bool:
    """Check whether a set of 2D points is collinear within ``area_tol``."""
    if len(xy) < 3:
        return True
    p0 = xy[0]
    vecs = xy[1:] - p0
    # Find the point farthest from p0 to form a stable baseline
    norms_sq = np.sum(vecs * vecs, axis=1)
    far_idx = int(np.argmax(norms_sq))
    if norms_sq[far_idx] <= 0.0:
        return True
    base = vecs[far_idx]
    cross = np.abs(base[0] * vecs[:, 1] - base[1] * vecs[:, 0])
    max_area = 0.5 * float(np.max(cross))
    return max_area <= area_tol


def compute_hag_with_validity(
    xyz: np.ndarray,
    ground_mask: np.ndarray,
    dtm: DTMResult | None = None,
    max_nearest_dist: float = 15.0,
    allow_nearest_fallback: bool = True,
    collinear_area_tol: float = 1e-6,
    allow_extrapolation: bool = False,
) -> HAGResult:
    """Compute Height Above Ground with strict 3-state validity tracking.

    Parameters
    ----------
    xyz:
        Point coordinates of shape (N, 3).
    ground_mask:
        Boolean array of shape (N,) indicating ground points.
    dtm:
        Optional ``DTMResult``. When provided, any query point landing in a
        DTM nodata cell is marked invalid (``hag_valid = 0``, ``hag = np.nan``).
    max_nearest_dist:
        Maximum 2D distance (metres) for valid nearest-ground fallback
        (``hag_valid = 2``). Points beyond this limit receive ``hag_valid = 0``
        and ``hag = np.nan``.
    allow_nearest_fallback:
        Whether to permit nearest-ground fallback (state 2) for points outside
        the Delaunay convex hull that are otherwise eligible.
    collinear_area_tol:
        Minimum non-degenerate 2D triangle area (m^2). Triangles with area <=
        this tolerance (or globally collinear/duplicate ground sets) are
        rejected as degenerate (``hag_valid = 0``, ``hag = np.nan``).
    allow_extrapolation:
        When ``False`` (default), points outside the global ground XY bounding
        box are strictly marked invalid (``hag_valid = 0``, ``hag = np.nan``).

    Returns
    -------
    HAGResult
        ``hag`` (float32, NaN where invalid), ``hag_valid`` (uint8 in {0, 1, 2}),
        and ``diagnostics`` dict with per-regime counts.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")

    gmask = np.asarray(ground_mask, dtype=bool)
    if gmask.ndim != 1 or gmask.shape[0] != pts.shape[0]:
        raise ValueError(
            f"ground_mask shape {gmask.shape} does not match xyz length {pts.shape[0]}."
        )
    if max_nearest_dist < 0.0:
        raise ValueError(f"max_nearest_dist must be >= 0, got {max_nearest_dist}.")
    if collinear_area_tol < 0.0:
        raise ValueError(f"collinear_area_tol must be >= 0, got {collinear_area_tol}.")

    n_points = pts.shape[0]
    hag = np.full(n_points, np.nan, dtype=np.float32)
    hag_valid = np.full(n_points, HAG_INVALID, dtype=np.uint8)

    finite_pts = np.all(np.isfinite(pts), axis=1)
    n_non_finite = int(np.sum(~finite_pts))

    valid_ground = gmask & finite_pts
    g_pts = pts[valid_ground]
    n_ground = int(g_pts.shape[0])

    if n_points == 0 or n_ground == 0:
        return HAGResult(
            hag=hag,
            hag_valid=hag_valid,
            diagnostics={
                "n_total": n_points,
                "n_ground_points": n_ground,
                "n_unique_ground_xy": 0,
                "n_duplicate_ground_xy": 0,
                "n_valid_delaunay": 0,
                "n_valid_nearest": 0,
                "n_invalid": n_points,
                "n_degenerate_triangulation": 0,
                "n_outside_ground_bbox": 0,
                "n_excessive_nearest_dist": 0,
                "n_dtm_nodata": 0,
                "n_non_finite_input": n_non_finite,
                "delaunay_succeeded": False,
                "ground_bbox": None,
            },
        )

    gx_min, gy_min = float(np.min(g_pts[:, 0])), float(np.min(g_pts[:, 1]))
    gx_max, gy_max = float(np.max(g_pts[:, 0])), float(np.max(g_pts[:, 1]))
    ground_bbox = {
        "x_min": gx_min,
        "x_max": gx_max,
        "y_min": gy_min,
        "y_max": gy_max,
    }

    # Regime 6: DTM nodata check (when DTM is supplied)
    dtm_nodata_mask = np.zeros(n_points, dtype=bool)
    if dtm is not None:
        dtm_elev = dtm.query_elevation(pts[:, :2])
        dtm_nodata_mask = finite_pts & np.isnan(dtm_elev)

    # Regime 4: Outside global ground bounding box
    outside_bbox_mask = finite_pts & (
        (pts[:, 0] < gx_min)
        | (pts[:, 0] > gx_max)
        | (pts[:, 1] < gy_min)
        | (pts[:, 1] > gy_max)
    )
    blocked_outside_bbox = outside_bbox_mask & (not allow_extrapolation)

    # Deduplicate XY ground points and attempt Delaunay triangulation
    unique_xy, unique_z, n_dup_xy = _deduplicate_ground_xy(g_pts)
    n_unique_xy = int(unique_xy.shape[0])

    tri: Delaunay | None = None
    simplex_areas: np.ndarray | None = None
    globally_degenerate = False

    if n_unique_xy < 3 or _is_globally_collinear(unique_xy, collinear_area_tol):
        globally_degenerate = True
    else:
        try:
            tri = Delaunay(unique_xy)
            simplex_areas = _triangle_areas(unique_xy, tri.simplices)
            if not np.any(simplex_areas > collinear_area_tol):
                globally_degenerate = True
                tri = None
        except QhullError:
            globally_degenerate = True
            tri = None

    eligible = finite_pts & ~dtm_nodata_mask & ~blocked_outside_bbox

    n_degenerate = 0
    n_excessive_dist = 0

    if globally_degenerate or tri is None or simplex_areas is None:
        # Regime 2: Degenerate Delaunay triangulation (collinear or duplicate XY
        # ground neighbours). Must NOT return valid HAG=0; strictly invalid/NaN.
        n_degenerate = int(np.sum(eligible))
    else:
        elig_idx = np.flatnonzero(eligible)
        if elig_idx.size > 0:
            query_xy = pts[elig_idx, :2]
            query_z = pts[elig_idx, 2]

            simplex_ids = tri.find_simplex(query_xy)
            in_hull = simplex_ids >= 0

            # Check in-hull triangles for degeneracy vs valid interpolation
            if np.any(in_hull):
                in_hull_pos = np.flatnonzero(in_hull)
                s_ids = simplex_ids[in_hull_pos]
                areas = simplex_areas[s_ids]

                valid_tri_mask = areas > collinear_area_tol
                degen_tri_mask = ~valid_tri_mask
                n_degenerate = int(np.sum(degen_tri_mask))

                if np.any(valid_tri_mask):
                    v_pos = in_hull_pos[valid_tri_mask]
                    v_sids = s_ids[valid_tri_mask]
                    v_xy = query_xy[v_pos]

                    # Compute exact barycentric coordinates from Delaunay transform
                    transform = tri.transform[v_sids]  # (K, 3, 2)
                    delta = v_xy - transform[:, 2, :]  # (K, 2)
                    b01 = np.einsum("ijk,ik->ij", transform[:, :2, :], delta)
                    b2 = 1.0 - np.sum(b01, axis=1)

                    verts = tri.simplices[v_sids]  # (K, 3)
                    z_verts = unique_z[verts]  # (K, 3)
                    ground_z = (
                        b01[:, 0] * z_verts[:, 0]
                        + b01[:, 1] * z_verts[:, 1]
                        + b2 * z_verts[:, 2]
                    )

                    target_indices = elig_idx[v_pos]
                    hag[target_indices] = (query_z[v_pos] - ground_z).astype(np.float32)
                    hag_valid[target_indices] = HAG_VALID_DELAUNAY

            # Outside convex hull (but inside ground bbox or allow_extrapolation=True)
            out_hull = ~in_hull
            if np.any(out_hull) and allow_nearest_fallback:
                out_pos = np.flatnonzero(out_hull)
                tree = cKDTree(unique_xy)
                nn_dist, nn_idx = tree.query(query_xy[out_pos], k=1)

                within_bound = nn_dist <= max_nearest_dist
                excessive = ~within_bound
                n_excessive_dist = int(np.sum(excessive))

                if np.any(within_bound):
                    ok_pos = out_pos[within_bound]
                    ok_nn = nn_idx[within_bound]
                    target_indices = elig_idx[ok_pos]
                    hag[target_indices] = (query_z[ok_pos] - unique_z[ok_nn]).astype(
                        np.float32
                    )
                    hag_valid[target_indices] = HAG_VALID_NEAREST

    # Enforce strict Revision 3.1 invariant: invalid HAG must always be NaN
    invalid_mask = hag_valid == HAG_INVALID
    hag[invalid_mask] = np.nan

    diagnostics: dict[str, Any] = {
        "n_total": n_points,
        "n_ground_points": n_ground,
        "n_unique_ground_xy": n_unique_xy,
        "n_duplicate_ground_xy": n_dup_xy,
        "n_valid_delaunay": int(np.sum(hag_valid == HAG_VALID_DELAUNAY)),
        "n_valid_nearest": int(np.sum(hag_valid == HAG_VALID_NEAREST)),
        "n_invalid": int(np.sum(invalid_mask)),
        "n_degenerate_triangulation": n_degenerate,
        "n_outside_ground_bbox": int(np.sum(blocked_outside_bbox & ~dtm_nodata_mask)),
        "n_excessive_nearest_dist": n_excessive_dist,
        "n_dtm_nodata": int(np.sum(dtm_nodata_mask)),
        "n_non_finite_input": n_non_finite,
        "delaunay_succeeded": bool(tri is not None and not globally_degenerate),
        "ground_bbox": ground_bbox,
    }

    return HAGResult(hag=hag, hag_valid=hag_valid, diagnostics=diagnostics)
