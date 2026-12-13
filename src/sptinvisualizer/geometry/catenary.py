"""3D Catenary RANSAC for overhead conductor modeling.

Implements a Dalitz et al. (PowLiDFR)-inspired 3D catenary fitting procedure:
1. Estimates a vertical plane containing the wire span in XY.
2. Projects candidate points into the 2D plane coordinates (s, z).
3. Fits the catenary equation z(s) = z0 + a * cosh((s - s0) / a) with physical
   sag parameter bounds using RANSAC + nonlinear least-squares refinement.

Reference:
    Dalitz, C., Schramke, T., & Jeltsch, M. (2017). Iterative Hough Transform
    for Line Detection in 3D Point Clouds / PowLiDFR catenary modeling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Tuple

import numpy as np
from scipy.optimize import least_squares


@dataclass
class CatenaryFitResult:
    """Result of 3D vertical-plane + 2D catenary RANSAC fitting."""

    valid: bool
    inlier_mask: np.ndarray
    plane_normal: np.ndarray
    origin_xy: np.ndarray
    direction_xy: np.ndarray
    a: float
    s0: float
    z0: float
    rmse: float
    residual_distances: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def project_points(self, points_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points into along-span coordinate s and lateral offset d_perp."""
        pts = np.asarray(points_3d, dtype=np.float64)
        rel_xy = pts[:, :2] - self.origin_xy[None, :]
        s = rel_xy @ self.direction_xy
        d_perp = rel_xy @ self.plane_normal[:2]
        return s, d_perp

    def evaluate_z(self, s: np.ndarray) -> np.ndarray:
        """Evaluate fitted catenary elevation z(s) = z0 + a * cosh((s - s0) / a)."""
        s_arr = np.asarray(s, dtype=np.float64)
        arg = np.clip((s_arr - self.s0) / self.a, -50.0, 50.0)
        return self.z0 + self.a * np.cosh(arg)


def _invalid_result(n_points: int, reason: str) -> CatenaryFitResult:
    return CatenaryFitResult(
        valid=False,
        inlier_mask=np.zeros(n_points, dtype=bool),
        plane_normal=np.zeros(3, dtype=np.float64),
        origin_xy=np.zeros(2, dtype=np.float64),
        direction_xy=np.zeros(2, dtype=np.float64),
        a=float("nan"),
        s0=float("nan"),
        z0=float("nan"),
        rmse=float("inf"),
        residual_distances=np.full(n_points, np.inf, dtype=np.float64),
        diagnostics={"reason": reason, "n_points": int(n_points)},
    )


def _parabolic_catenary_init(
    s: np.ndarray,
    z: np.ndarray,
    a_min: float,
    a_max: float,
) -> Tuple[float, float, float]:
    """Initialize (a, s0, z0) from a 2nd-order Taylor approximation of cosh."""
    s_mean = float(np.mean(s))
    s_centered = s - s_mean
    z_min = float(np.min(z))

    if s.size >= 3 and np.ptp(s) > 1e-6:
        try:
            # z ≈ c2 * s_c^2 + c1 * s_c + c0
            coeffs = np.polyfit(s_centered, z, deg=2)
            c2, c1, c0 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
            if np.isfinite(c2) and c2 > 1e-6:
                a_init = float(np.clip(1.0 / (2.0 * c2), a_min, a_max))
                s0_init = float(s_mean - c1 / (2.0 * c2))
                s0_init = float(np.clip(s0_init, np.min(s) - 2.0 * np.ptp(s), np.max(s) + 2.0 * np.ptp(s)))
                z_vertex = c0 - (c1 * c1) / (4.0 * c2)
                z0_init = float(z_vertex - a_init)
                if np.isfinite(z0_init):
                    return a_init, s0_init, z0_init
        except (np.linalg.LinAlgError, ValueError):
            pass

    a_init = float(np.clip(200.0, a_min, a_max))
    s0_init = s_mean
    z0_init = z_min - a_init
    return a_init, s0_init, z0_init


def _fit_2d_catenary_nlls(
    s: np.ndarray,
    z: np.ndarray,
    a_bounds: Tuple[float, float],
    max_nfev: int = 80,
) -> Tuple[bool, float, float, float]:
    """Fit z(s) = z0 + a * cosh((s - s0) / a) via bounded nonlinear least squares."""
    a_min, a_max = float(a_bounds[0]), float(a_bounds[1])
    if s.size < 3 or np.ptp(s) < 1e-4:
        return False, float("nan"), float("nan"), float("nan")

    a0, s0_init, z0_init = _parabolic_catenary_init(s, z, a_min, a_max)
    span = max(float(np.ptp(s)), 1.0)
    s_lo = float(np.min(s)) - 5.0 * span
    s_hi = float(np.max(s)) + 5.0 * span
    s0_init = float(np.clip(s0_init, s_lo + 1e-3, s_hi - 1e-3))

    def residuals(params: np.ndarray) -> np.ndarray:
        a_val, s0_val, z0_val = params
        arg = np.clip((s - s0_val) / a_val, -50.0, 50.0)
        return (z0_val + a_val * np.cosh(arg)) - z

    try:
        res = least_squares(
            residuals,
            x0=np.array([a0, s0_init, z0_init], dtype=np.float64),
            bounds=(
                np.array([a_min, s_lo, -1e6], dtype=np.float64),
                np.array([a_max, s_hi, 1e6], dtype=np.float64),
            ),
            loss="soft_l1",
            f_scale=0.1,
            max_nfev=max_nfev,
        )
    except Exception:
        return False, float("nan"), float("nan"), float("nan")

    a_fit, s0_fit, z0_fit = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    if not (np.isfinite(a_fit) and np.isfinite(s0_fit) and np.isfinite(z0_fit)):
        return False, float("nan"), float("nan"), float("nan")
    return True, a_fit, s0_fit, z0_fit


def _fit_vertical_plane_xy(xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 2D line (vertical plane in 3D) to XY points via SVD."""
    origin_xy = np.mean(xy, axis=0)
    centered = xy - origin_xy[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction_xy = vt[0]
    norm = float(np.linalg.norm(direction_xy))
    if norm < 1e-12:
        direction_xy = np.array([1.0, 0.0], dtype=np.float64)
    else:
        direction_xy = direction_xy / norm
    # Canonical orientation for determinism
    if direction_xy[0] < 0 or (abs(direction_xy[0]) < 1e-12 and direction_xy[1] < 0):
        direction_xy = -direction_xy
    plane_normal = np.array([-direction_xy[1], direction_xy[0], 0.0], dtype=np.float64)
    return origin_xy, direction_xy, plane_normal


def _compute_3d_residuals(
    points_3d: np.ndarray,
    origin_xy: np.ndarray,
    direction_xy: np.ndarray,
    plane_normal: np.ndarray,
    a: float,
    s0: float,
    z0: float,
) -> np.ndarray:
    """Compute combined 3D distance (lateral plane offset + vertical catenary residual)."""
    rel_xy = points_3d[:, :2] - origin_xy[None, :]
    s = rel_xy @ direction_xy
    d_perp = rel_xy @ plane_normal[:2]
    arg = np.clip((s - s0) / a, -50.0, 50.0)
    z_pred = z0 + a * np.cosh(arg)
    dz = points_3d[:, 2] - z_pred
    return np.hypot(d_perp, dz)


def fit_catenary_ransac(
    points_3d: np.ndarray,
    inlier_threshold: float = 0.25,
    max_iterations: int = 300,
    min_inliers: int = 8,
    random_state: int = 42,
    a_bounds: Tuple[float, float] = (5.0, 10000.0),
    min_span_length: float = 2.0,
) -> CatenaryFitResult:
    """Fit a 3D vertical-plane catenary curve using RANSAC + NLLS refinement.

    Args:
        points_3d: Array of shape (M, 3) with XYZ coordinates in metres.
        inlier_threshold: Maximum 3D residual (metres) for a point to be an inlier.
        max_iterations: Maximum number of RANSAC sampling iterations.
        min_inliers: Minimum number of inliers required for a valid catenary.
        random_state: Seed for deterministic sampling.
        a_bounds: Physical lower and upper bounds on catenary parameter `a` (metres).
        min_span_length: Minimum along-span extent (metres) of inliers.

    Returns:
        CatenaryFitResult containing fitted parameters, inlier mask, residuals,
        and validity flag.
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_3d must have shape (M, 3), got {pts.shape}")

    n_points = pts.shape[0]
    if n_points < max(min_inliers, 3):
        return _invalid_result(n_points, f"insufficient_points:{n_points}<{max(min_inliers, 3)}")

    finite_mask = np.all(np.isfinite(pts), axis=1)
    if int(np.sum(finite_mask)) < max(min_inliers, 3):
        return _invalid_result(n_points, "insufficient_finite_points")

    if inlier_threshold <= 0:
        raise ValueError(f"inlier_threshold must be > 0, got {inlier_threshold}")
    if a_bounds[0] <= 0 or a_bounds[1] <= a_bounds[0]:
        raise ValueError(f"Invalid a_bounds: {a_bounds}")

    rng = np.random.default_rng(random_state)
    finite_indices = np.flatnonzero(finite_mask)
    n_finite = finite_indices.size

    best_count = 0
    best_rmse = float("inf")
    best_params: Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float] | None = None

    # Include 1 deterministic PCA-plane hypothesis before random sampling
    n_iters = max(1, int(max_iterations))
    for it in range(n_iters):
        if it == 0:
            origin_xy, direction_xy, plane_normal = _fit_vertical_plane_xy(pts[finite_indices, :2])
            rel_xy = pts[finite_indices, :2] - origin_xy[None, :]
            d_perp = np.abs(rel_xy @ plane_normal[:2])
            plane_candidates = finite_indices[d_perp <= inlier_threshold * 1.5]
            if plane_candidates.size < min_inliers:
                continue
            s_cand = (pts[plane_candidates, :2] - origin_xy[None, :]) @ direction_xy
            z_cand = pts[plane_candidates, 2]
            ok, a_val, s0_val, z0_val = _fit_2d_catenary_nlls(s_cand, z_cand, a_bounds, max_nfev=50)
            if not ok:
                continue
        else:
            sample = rng.choice(finite_indices, size=3, replace=False)
            p0, p1, p2 = pts[sample[0]], pts[sample[1]], pts[sample[2]]
            d_xy = p1[:2] - p0[:2]
            d_norm = float(np.linalg.norm(d_xy))
            if d_norm < 0.5:
                continue
            direction_xy = d_xy / d_norm
            plane_normal = np.array([-direction_xy[1], direction_xy[0], 0.0], dtype=np.float64)
            origin_xy = p0[:2]

            # Check 3rd point lies close to the vertical plane
            d_perp_p2 = abs(float((p2[:2] - origin_xy) @ plane_normal[:2]))
            if d_perp_p2 > inlier_threshold * 2.0:
                continue

            s3 = np.array(
                [
                    0.0,
                    d_norm,
                    float((p2[:2] - origin_xy) @ direction_xy),
                ],
                dtype=np.float64,
            )
            z3 = np.array([p0[2], p1[2], p2[2]], dtype=np.float64)
            if np.ptp(s3) < 0.5:
                continue

            # Fast parabolic estimate on the 3 sampled points
            a_val, s0_val, z0_val = _parabolic_catenary_init(s3, z3, a_bounds[0], a_bounds[1])

        residuals = np.full(n_points, np.inf, dtype=np.float64)
        residuals[finite_indices] = _compute_3d_residuals(
            pts[finite_indices], origin_xy, direction_xy, plane_normal, a_val, s0_val, z0_val
        )
        inliers = residuals <= inlier_threshold
        count = int(np.sum(inliers))
        if count < min_inliers:
            continue

        inlier_rmse = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
        if count > best_count or (count == best_count and inlier_rmse < best_rmse):
            best_count = count
            best_rmse = inlier_rmse
            best_params = (origin_xy, direction_xy, plane_normal, a_val, s0_val, z0_val)
            # Early stop if virtually all finite points are inliers with tight RMSE
            if count >= int(0.95 * n_finite) and inlier_rmse < 0.25 * inlier_threshold and it >= 10:
                break

    if best_params is None:
        return _invalid_result(n_points, "no_ransac_consensus")

    # Refit vertical plane and 2D catenary on all consensus inliers
    origin_xy, direction_xy, plane_normal, a_val, s0_val, z0_val = best_params
    init_residuals = np.full(n_points, np.inf, dtype=np.float64)
    init_residuals[finite_indices] = _compute_3d_residuals(
        pts[finite_indices], origin_xy, direction_xy, plane_normal, a_val, s0_val, z0_val
    )
    inlier_mask = init_residuals <= inlier_threshold
    inlier_pts = pts[inlier_mask]

    origin_xy, direction_xy, plane_normal = _fit_vertical_plane_xy(inlier_pts[:, :2])
    s_in = (inlier_pts[:, :2] - origin_xy[None, :]) @ direction_xy
    z_in = inlier_pts[:, 2]
    ok, a_refit, s0_refit, z0_refit = _fit_2d_catenary_nlls(s_in, z_in, a_bounds, max_nfev=150)
    if not ok:
        return _invalid_result(n_points, "nlls_refit_failed")

    final_residuals = np.full(n_points, np.inf, dtype=np.float64)
    final_residuals[finite_indices] = _compute_3d_residuals(
        pts[finite_indices], origin_xy, direction_xy, plane_normal, a_refit, s0_refit, z0_refit
    )
    final_inliers = final_residuals <= inlier_threshold
    n_final_inliers = int(np.sum(final_inliers))
    if n_final_inliers < min_inliers:
        return _invalid_result(n_points, f"refit_inliers_below_min:{n_final_inliers}<{min_inliers}")

    s_final = (pts[final_inliers, :2] - origin_xy[None, :]) @ direction_xy
    span_length = float(np.ptp(s_final))
    if span_length < min_span_length:
        return _invalid_result(n_points, f"span_length_too_short:{span_length:.2f}m")

    final_rmse = float(np.sqrt(np.mean(final_residuals[final_inliers] ** 2)))
    return CatenaryFitResult(
        valid=True,
        inlier_mask=final_inliers,
        plane_normal=plane_normal,
        origin_xy=origin_xy,
        direction_xy=direction_xy,
        a=a_refit,
        s0=s0_refit,
        z0=z0_refit,
        rmse=final_rmse,
        residual_distances=final_residuals,
        diagnostics={
            "n_points": int(n_points),
            "n_inliers": n_final_inliers,
            "inlier_ratio": float(n_final_inliers / max(n_finite, 1)),
            "span_length_m": span_length,
            "a_bounds": list(a_bounds),
        },
    )
