"""Stage B: Global per-span 3D catenary reconstruction (SPTinVisualizer v8.5).

Adapted from Dalitz et al. (arXiv:2611.21438v1) and PCGrid (Sensors 2025, 25(20), 6448):
- Builds a local span coordinate system `(s, t, z)` for each validated support span.
- Separates multi-level, parallel, and bundled conductors (e.g. 4-cable bundles)
  before fitting individual 5-parameter 3D catenaries:
      t(s) = t0 + t1 * s
      z(s) = a * (cosh((s - b) / a) - 1) + c
- Uses RANSAC + nonlinear least-squares refinement (`scipy.optimize.least_squares`)
  with strict physical validity checks (positive sag parameter `a`, plausible sag,
  RMSE bound, longitudinal coverage) and implausible-fit rejection.
- **Strict Classification Envelope Rule:**
  The configurable tubular envelope (0.75–1.25 m) is ONLY a candidate-search region,
  NEVER automatic relabeling. Re-assignment requires curve proximity, span membership,
  compatible wire evidence/orientation, and absence of strong contradicting structural
  evidence (building roof, dense foliage, validated support); ambiguous points abstain.
- **Conservative Guard-Wire (ASPRS 13) Distinction:**
  Never blindly labels the highest curve as guard wire; requires lower validated
  conductors plus GridNet guard-wire evidence or tower-apex structural clearance.
- **Zero Synthetic LAS Points:** Fitted catenaries are persisted separately as
  `catenary_models.json` (and optional GeoJSON); original LAS points are never modified.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from scipy.optimize import least_squares

from ..config.classes import ASPRSClass, AssetType
from .pcgrid_topology import SpanEdge, SupportCandidate, pcgrid_2d_cluster


@dataclass
class CatenaryCurveModel:
    """Validated 5-parameter 3D catenary curve within a single corridor span."""

    curve_id: int
    span_id: int
    support_u: int
    support_v: int
    origin_xy: tuple[float, float]
    unit_dir_xy: tuple[float, float]
    s_min: float
    s_max: float
    span_length_m: float
    # 3D catenary parameters: t(s) = t0 + t1*s, z(s) = a*(cosh((s-b)/a) - 1) + c
    t0: float
    t1: float
    a: float
    b: float
    c: float
    rmse_m: float
    inlier_count: int
    longitudinal_coverage: float
    is_guard_wire: bool
    asprs_class: int
    mean_wire_prob: float
    mean_guard_prob: float


@dataclass
class CatenaryCorridorResult:
    """Point-aligned Stage B evidence (no synthetic points) and fitted curve models."""

    curve_id_per_point: np.ndarray        # (N,) int32 (0 = none)
    wire_asprs_per_point: np.ndarray      # (N,) uint8 (0 = unset, 13 = guard, 14 = conductor)
    wire_evidence_score: np.ndarray       # (N,) float32 in [0, 1]
    abstained_mask: np.ndarray            # (N,) bool (inside envelope but ambiguous/contradicted)
    curves: list[CatenaryCurveModel]
    diagnostics: dict[str, Any] = field(default_factory=dict)


DEFAULT_CATENARY_CONFIG: dict[str, Any] = {
    "seed_wire_prob_threshold": 0.40,
    "min_seed_points_per_curve": 10,
    "corridor_half_width_m": 5.5,
    "bundle_cluster_cell_m": 0.45,
    "bundle_min_cell_pts": 1,
    "bundle_eps_cells": 1,
    # RANSAC + nonlinear catenary fit
    "ransac_iters": 60,
    "ransac_inlier_tol_m": 0.35,
    "min_a_param": 15.0,
    "max_a_param": 25000.0,
    "max_rmse_m": 0.35,
    "min_curve_coverage": 0.30,
    "max_sag_to_span_ratio": 0.25,
    # Evidence-gated classification envelope (search region ONLY, never blind relabel)
    "envelope_search_radius_m": 1.0,       # configurable in [0.75, 1.25] m
    "core_accept_radius_m": 0.55,
    "candidate_min_wire_prob": 0.20,
    "strong_building_reject_prob": 0.60,
    "strong_veg_reject_prob": 0.68,
    "min_wire_hag_m": 2.5,
    # Conservative guard-wire distinction
    "guard_wire_min_clearance_m": 1.5,
    "guard_wire_prob_threshold": 0.25,
    "random_seed": 42,
}


def eval_catenary_z(s: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Evaluate z(s) = a * (cosh((s - b) / a) - 1) + c safely without overflow."""
    arg = np.clip((s - b) / max(a, 1e-6), -40.0, 40.0)
    return a * (np.cosh(arg) - 1.0) + c


def fit_catenary_5param(
    s: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    span_length: float,
    cfg: Mapping[str, Any],
    rng: np.random.Generator,
) -> Optional[dict[str, Any]]:
    """Fit 5-parameter 3D catenary via RANSAC + nonlinear least-squares refinement.

    Returns dict of fitted parameters and quality metrics, or None if implausible.
    """
    n = int(s.size)
    if n < int(cfg["min_seed_points_per_curve"]):
        return None
    s_span = float(np.max(s) - np.min(s))
    if s_span < max(3.0, 0.20 * span_length):
        return None

    # 1. Robust lateral line fit t(s) = t0 + t1 * s (with small slope clamp)
    s_mean = float(np.mean(s))
    t_mean = float(np.mean(t))
    ds = s - s_mean
    denom = float(np.dot(ds, ds))
    t1 = float(np.dot(ds, t - t_mean) / denom) if denom > 1e-6 else 0.0
    t1 = float(np.clip(t1, -0.15, 0.15))
    t0 = t_mean - t1 * s_mean

    t_res = np.abs(t - (t0 + t1 * s))
    lat_inliers = t_res <= max(float(cfg["ransac_inlier_tol_m"]) * 1.5, 0.45)
    if int(np.sum(lat_inliers)) < int(cfg["min_seed_points_per_curve"]):
        return None

    # 2. RANSAC over 3-point subsamples in (s, z) using parabolic initialization
    inlier_tol = float(cfg["ransac_inlier_tol_m"])
    min_a = float(cfg["min_a_param"])
    max_a = float(cfg["max_a_param"])

    best_inliers = np.zeros(n, dtype=bool)
    best_params: Optional[tuple[float, float, float]] = None
    best_count = 0

    lat_idx = np.flatnonzero(lat_inliers)
    n_iters = int(cfg["ransac_iters"])

    for _ in range(n_iters):
        sample = rng.choice(lat_idx, size=3, replace=False)
        ss = s[sample]
        zz = z[sample]
        if np.min(np.diff(np.sort(ss))) < 0.5:
            continue
        # Centered quadratic z = q2*(s - sm)^2 + q1*(s - sm) + q0
        sm = float(np.mean(ss))
        u = ss - sm
        A = np.column_stack([u * u, u, np.ones(3, dtype=np.float64)])
        try:
            q2, q1, q0 = np.linalg.solve(A, zz)
        except np.linalg.LinAlgError:
            continue
        # Reject inverted arches (negative sag) unless nearly straight
        if q2 < 1e-7:
            a_init = max_a * 0.5
            b_init = sm
            c_init = float(np.min(zz))
        else:
            a_init = float(np.clip(1.0 / (2.0 * q2), min_a, max_a))
            b_init = float(sm - q1 / (2.0 * q2))
            c_init = float(q0 - (q1 * q1) / (4.0 * q2))

        z_pred = eval_catenary_z(s, a_init, b_init, c_init)
        err_3d = np.hypot(t - (t0 + t1 * s), z - z_pred)
        inl = err_3d <= inlier_tol
        cnt = int(np.sum(inl))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl
            best_params = (a_init, b_init, c_init)

    if best_params is None or best_count < int(cfg["min_seed_points_per_curve"]):
        return None

    # 3. Nonlinear least-squares refinement on RANSAC inliers
    s_in = s[best_inliers]
    t_in = t[best_inliers]
    z_in = z[best_inliers]

    # Re-fit lateral line on inliers
    sm_in = float(np.mean(s_in))
    tm_in = float(np.mean(t_in))
    ds_in = s_in - sm_in
    den_in = float(np.dot(ds_in, ds_in))
    t1_ref = float(np.clip(np.dot(ds_in, t_in - tm_in) / max(den_in, 1e-6), -0.15, 0.15))
    t0_ref = tm_in - t1_ref * sm_in

    a0, b0, c0 = best_params
    b_lo = float(np.min(s_in)) - 2.0 * span_length
    b_hi = float(np.max(s_in)) + 2.0 * span_length
    c_lo = float(np.min(z_in)) - 50.0
    c_hi = float(np.max(z_in)) + 50.0
    p0 = np.array(
        [
            float(np.clip(a0, min_a, max_a)),
            float(np.clip(b0, b_lo, b_hi)),
            float(np.clip(c0, c_lo, c_hi)),
        ],
        dtype=np.float64,
    )

    try:
        res = least_squares(
            lambda p: eval_catenary_z(s_in, p[0], p[1], p[2]) - z_in,
            x0=p0,
            bounds=([min_a, b_lo, c_lo], [max_a, b_hi, c_hi]),
            loss="soft_l1",
            f_scale=0.15,
            max_nfev=120,
        )
        a_opt, b_opt, c_opt = float(res.x[0]), float(res.x[1]), float(res.x[2])
    except Exception:
        a_opt, b_opt, c_opt = float(p0[0]), float(p0[1]), float(p0[2])

    # 4. Physical plausibility & residual verification
    z_fit = eval_catenary_z(s_in, a_opt, b_opt, c_opt)
    t_fit = t0_ref + t1_ref * s_in
    d3d = np.hypot(t_in - t_fit, z_in - z_fit)
    rmse = float(np.sqrt(np.mean(d3d * d3d)))
    if rmse > float(cfg["max_rmse_m"]):
        return None

    # Check sag plausibility over span endpoints
    z_end0 = float(eval_catenary_z(np.array([0.0]), a_opt, b_opt, c_opt)[0])
    z_end1 = float(eval_catenary_z(np.array([span_length]), a_opt, b_opt, c_opt)[0])
    z_mid = float(eval_catenary_z(np.array([0.5 * span_length]), a_opt, b_opt, c_opt)[0])
    sag = max(0.5 * (z_end0 + z_end1) - z_mid, 0.0)
    if sag > float(cfg["max_sag_to_span_ratio"]) * span_length:
        return None

    # Longitudinal coverage of inliers along span
    n_bins = 10
    b_idx = np.clip(np.floor(s_in / max(span_length, 1e-6) * n_bins).astype(np.int32), 0, n_bins - 1)
    coverage = float(len(np.unique(b_idx)) / n_bins)
    if coverage < float(cfg["min_curve_coverage"]):
        return None

    return {
        "t0": t0_ref,
        "t1": t1_ref,
        "a": a_opt,
        "b": b_opt,
        "c": c_opt,
        "rmse_m": rmse,
        "inlier_count": int(s_in.size),
        "longitudinal_coverage": coverage,
        "s_min": float(np.min(s_in)),
        "s_max": float(np.max(s_in)),
    }


def reconstruct_corridor_catenaries(
    xyz: np.ndarray,
    hag: np.ndarray,
    supports: list[SupportCandidate],
    spans: list[SpanEdge],
    dales_probs: Optional[np.ndarray] = None,
    gridnet_probs: Optional[np.ndarray] = None,
    support_object_ids: Optional[np.ndarray] = None,
    support_asset_types: Optional[np.ndarray] = None,
    conductor_cluster_ids: Optional[np.ndarray] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> CatenaryCorridorResult:
    """Run Stage B global per-span 3D catenary reconstruction & evidence-gated assignment.

    Never adds synthetic points; preserves exact point count and ordering `0..N-1`.
    """
    cfg = dict(DEFAULT_CATENARY_CONFIG)
    if config:
        cfg.update(config)

    n = int(xyz.shape[0])
    curve_id_pt = np.zeros(n, dtype=np.int32)
    wire_asprs_pt = np.zeros(n, dtype=np.uint8)
    wire_score_pt = np.zeros(n, dtype=np.float32)
    abstained_mask = np.zeros(n, dtype=bool)
    best_dist_pt = np.full(n, np.inf, dtype=np.float32)

    if n == 0 or (not spans and conductor_cluster_ids is None):
        return CatenaryCorridorResult(
            curve_id_per_point=curve_id_pt,
            wire_asprs_per_point=wire_asprs_pt,
            wire_evidence_score=wire_score_pt,
            abstained_mask=abstained_mask,
            curves=[],
            diagnostics={"n_spans_input": len(spans), "n_curves_fitted": 0},
        )

    hag_arr = np.asarray(hag, dtype=np.float64)
    hag_ok = np.isfinite(hag_arr) & (hag_arr >= float(cfg["min_wire_hag_m"]))

    dales_wire = (
        np.asarray(dales_probs[:, 4], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    dales_bldg = (
        np.asarray(dales_probs[:, 7], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    dales_veg = (
        np.asarray(dales_probs[:, 1], dtype=np.float32)
        if dales_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    gn_cond = (
        np.asarray(gridnet_probs[:, 1], dtype=np.float32)
        if gridnet_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    gn_guard = (
        np.asarray(gridnet_probs[:, 2], dtype=np.float32)
        if gridnet_probs is not None
        else np.zeros(n, dtype=np.float32)
    )
    wire_prob = np.maximum(dales_wire, np.maximum(gn_cond, gn_guard))

    is_support_pt = (
        np.asarray(support_object_ids, dtype=np.uint32) > 0
        if support_object_ids is not None
        else np.zeros(n, dtype=bool)
    )

    sup_map = {s.support_id: s for s in supports}
    rng = np.random.default_rng(int(cfg["random_seed"]))
    curves: list[CatenaryCurveModel] = []
    next_cid = 1
    rejected_fits = 0

    # Determine if a support is a transmission tower (for conservative guard-wire check)
    tower_support_ids: set[int] = set()
    for s in supports:
        if s.mean_pylon_prob >= 0.40 or (s.z_max - s.z_min) >= 13.0:
            tower_support_ids.add(s.support_id)

    for span in spans:
        su = sup_map.get(span.support_u)
        sv = sup_map.get(span.support_v)
        if su is None or sv is None:
            continue

        ox, oy = su.centroid_xy
        dx = sv.centroid_xy[0] - ox
        dy = sv.centroid_xy[1] - oy
        L = float(np.hypot(dx, dy))
        if L < 5.0:
            continue
        ux, uy = dx / L, dy / L

        # Bounding-box prefilter for span corridor
        half_w = float(cfg["corridor_half_width_m"])
        x_lo = min(ox, sv.centroid_xy[0]) - half_w
        x_hi = max(ox, sv.centroid_xy[0]) + half_w
        y_lo = min(oy, sv.centroid_xy[1]) - half_w
        y_hi = max(oy, sv.centroid_xy[1]) + half_w
        z_lo = min(su.z_min, sv.z_min) + 1.0
        z_hi = max(su.z_max, sv.z_max) + 6.0

        box_mask = (
            hag_ok
            & ~is_support_pt
            & (xyz[:, 0] >= x_lo)
            & (xyz[:, 0] <= x_hi)
            & (xyz[:, 1] >= y_lo)
            & (xyz[:, 1] <= y_hi)
            & (xyz[:, 2] >= z_lo)
            & (xyz[:, 2] <= z_hi)
        )
        span_idx = np.flatnonzero(box_mask)
        if span_idx.size < int(cfg["min_seed_points_per_curve"]):
            continue

        pts = xyz[span_idx]
        rx = pts[:, 0] - ox
        ry = pts[:, 1] - oy
        s_all = rx * ux + ry * uy
        t_all = -rx * uy + ry * ux
        z_all = pts[:, 2]

        in_corridor = (s_all >= -0.5) & (s_all <= L + 0.5) & (np.abs(t_all) <= half_w)
        span_idx = span_idx[in_corridor]
        s_all = s_all[in_corridor]
        t_all = t_all[in_corridor]
        z_all = z_all[in_corridor]

        # Extract high-confidence conductor seeds
        seed_mask = wire_prob[span_idx] >= float(cfg["seed_wire_prob_threshold"])
        seed_local = np.flatnonzero(seed_mask)
        if seed_local.size < int(cfg["min_seed_points_per_curve"]):
            continue

        # Detrend Z along span (linear + gentle sag estimate) to separate parallel & bundled wires
        s_seed = s_all[seed_local]
        t_seed = t_all[seed_local]
        z_seed = z_all[seed_local]

        # Rough span-wide quadratic trend to flatten sag before 2D cross-section clustering
        u_norm = (s_seed / max(L, 1e-6)) - 0.5
        A_tr = np.column_stack([u_norm * u_norm, u_norm, np.ones_like(u_norm)])
        try:
            q_tr, _, _, _ = np.linalg.lstsq(A_tr, z_seed, rcond=None)
            z_detrend = z_seed - (q_tr[0] * u_norm * u_norm + q_tr[1] * u_norm)
        except np.linalg.LinAlgError:
            z_detrend = z_seed

        # Separate individual conductors / 4-cable bundles in (t, z_detrend) cross-section
        tz_feat = np.column_stack([t_seed, z_detrend])
        bundle_labels = pcgrid_2d_cluster(
            tz_feat,
            cell_size=float(cfg["bundle_cluster_cell_m"]),
            min_cell_pts=int(cfg["bundle_min_cell_pts"]),
            eps_cells=int(cfg["bundle_eps_cells"]),
        )

        span_curves: list[CatenaryCurveModel] = []
        for b_cid in range(1, int(bundle_labels.max()) + 1):
            b_mask = bundle_labels == b_cid
            if int(np.sum(b_mask)) < int(cfg["min_seed_points_per_curve"]):
                continue
            fit = fit_catenary_5param(
                s=s_seed[b_mask],
                t=t_seed[b_mask],
                z=z_seed[b_mask],
                span_length=L,
                cfg=cfg,
                rng=rng,
            )
            if fit is None:
                rejected_fits += 1
                continue

            b_global = span_idx[seed_local[b_mask]]
            span_curves.append(
                CatenaryCurveModel(
                    curve_id=next_cid,
                    span_id=span.span_id,
                    support_u=span.support_u,
                    support_v=span.support_v,
                    origin_xy=(ox, oy),
                    unit_dir_xy=(ux, uy),
                    s_min=fit["s_min"],
                    s_max=fit["s_max"],
                    span_length_m=L,
                    t0=fit["t0"],
                    t1=fit["t1"],
                    a=fit["a"],
                    b=fit["b"],
                    c=fit["c"],
                    rmse_m=fit["rmse_m"],
                    inlier_count=fit["inlier_count"],
                    longitudinal_coverage=fit["longitudinal_coverage"],
                    is_guard_wire=False,
                    asprs_class=int(ASPRSClass.WIRE_CONDUCTOR),
                    mean_wire_prob=float(np.mean(wire_prob[b_global])),
                    mean_guard_prob=float(np.mean(gn_guard[b_global])),
                )
            )
            next_cid += 1

        if not span_curves:
            continue

        # Conservative Guard-Wire (ASPRS 13) distinction:
        # NEVER blindly label the highest curve as guard wire. Require:
        # (a) >= 2 validated curves in span, AND
        # (b) vertical clearance >= guard_wire_min_clearance_m above lower conductor curve(s), AND
        # (c) either GridNet guard-wire evidence OR both endpoints are transmission towers.
        if len(span_curves) >= 2:
            mid_zs = [
                float(eval_catenary_z(np.array([0.5 * L]), cm.a, cm.b, cm.c)[0])
                for cm in span_curves
            ]
            max_z = max(mid_zs)
            lower_zs = [mz for mz in mid_zs if mz < max_z - float(cfg["guard_wire_min_clearance_m"])]
            both_towers = (span.support_u in tower_support_ids) and (span.support_v in tower_support_ids)
            if lower_zs:
                for cm, mz in zip(span_curves, mid_zs):
                    clearance = mz - max(lower_zs)
                    if clearance >= float(cfg["guard_wire_min_clearance_m"]) and (
                        cm.mean_guard_prob >= float(cfg["guard_wire_prob_threshold"]) or both_towers
                    ):
                        cm.is_guard_wire = True
                        cm.asprs_class = int(ASPRSClass.WIRE_GUARD)

        # Evidence-gated tubular classification envelope (search region ONLY!)
        env_r = float(cfg["envelope_search_radius_m"])
        core_r = float(cfg["core_accept_radius_m"])
        cand_w_min = float(cfg["candidate_min_wire_prob"])
        bldg_rej = float(cfg["strong_building_reject_prob"])
        veg_rej = float(cfg["strong_veg_reject_prob"])

        for cm in span_curves:
            t_pred = cm.t0 + cm.t1 * s_all
            z_pred = eval_catenary_z(s_all, cm.a, cm.b, cm.c)
            dist_3d = np.hypot(t_all - t_pred, z_all - z_pred).astype(np.float32)

            in_env = (dist_3d <= env_r) & (s_all >= 0.0) & (s_all <= L)
            if not np.any(in_env):
                continue

            env_local = np.flatnonzero(in_env)
            env_global = span_idx[env_local]
            d_env = dist_3d[env_local]
            w_p = wire_prob[env_global]
            b_p = dales_bldg[env_global]
            v_p = dales_veg[env_global]

            # Contradicting structural evidence check (building roof or dense foliage)
            contradicted = (
                ((b_p >= bldg_rej) & (w_p < 0.45))
                | ((v_p >= veg_rej) & (w_p < 0.45))
            )

            # Accept only when wire candidate support + curve proximity pass and not contradicted
            accepted = (
                ~contradicted
                & (
                    ((d_env <= core_r) & (w_p >= cand_w_min))
                    | ((d_env <= env_r) & (w_p >= 0.45))
                )
            )
            ambiguous = ~accepted & (d_env <= env_r)

            if np.any(ambiguous):
                abstained_mask[env_global[ambiguous]] = True

            if np.any(accepted):
                acc_global = env_global[accepted]
                acc_dist = d_env[accepted]
                better = acc_dist < best_dist_pt[acc_global]
                upd = acc_global[better]
                upd_d = acc_dist[better]
                best_dist_pt[upd] = upd_d
                curve_id_pt[upd] = cm.curve_id
                wire_asprs_pt[upd] = cm.asprs_class
                # Smooth distance-weighted evidence score in [0, 1]
                prox = np.clip(1.0 - upd_d / max(env_r, 1e-6), 0.0, 1.0)
                wire_score_pt[upd] = np.clip(0.45 * prox + 0.55 * wire_prob[upd], 0.0, 0.99).astype(np.float32)
                abstained_mask[upd] = False

        curves.extend(span_curves)

    # Open-ended / edge-exiting span fallback for PCGrid_3D conductor clusters not covered by two-support spans
    if conductor_cluster_ids is not None:
        cids_arr = np.asarray(conductor_cluster_ids, dtype=np.int32)
        env_r = float(cfg["envelope_search_radius_m"])
        core_r = float(cfg["core_accept_radius_m"])
        cand_w_min = float(cfg["candidate_min_wire_prob"])
        bldg_rej = float(cfg["strong_building_reject_prob"])
        veg_rej = float(cfg["strong_veg_reject_prob"])
        open_span_id = max([e.span_id for e in spans], default=0) + 1

        max_cl = int(cids_arr.max()) if cids_arr.size > 0 else 0
        for cl_id in range(1, max_cl + 1):
            cl_idx = np.flatnonzero(cids_arr == cl_id)
            if cl_idx.size < 25:
                continue
            if float(np.mean(curve_id_pt[cl_idx] > 0)) >= 0.50:
                continue
            pts_c = xyz[cl_idx]
            xy_c = pts_c[:, :2]
            mean_xy = np.mean(xy_c, axis=0)
            cov2 = ((xy_c - mean_xy).T @ (xy_c - mean_xy)) / max(len(xy_c), 1)
            ev2, evec2 = np.linalg.eigh(cov2)
            if ev2[1] < 1e-6 or (ev2[1] - ev2[0]) / ev2[1] < 0.70:
                continue
            axis = evec2[:, 1]
            ux, uy = float(axis[0]), float(axis[1])
            s_raw = (xy_c[:, 0] - mean_xy[0]) * ux + (xy_c[:, 1] - mean_xy[1]) * uy
            s_min_r, s_max_r = float(np.min(s_raw)), float(np.max(s_raw))
            L_open = s_max_r - s_min_r
            if L_open < 12.0:
                continue
            ox = float(mean_xy[0] + s_min_r * ux)
            oy = float(mean_xy[1] + s_min_r * uy)

            half_w = float(cfg["corridor_half_width_m"])
            x_lo, x_hi = float(np.min(pts_c[:, 0])) - half_w, float(np.max(pts_c[:, 0])) + half_w
            y_lo, y_hi = float(np.min(pts_c[:, 1])) - half_w, float(np.max(pts_c[:, 1])) + half_w
            z_lo, z_hi = float(np.min(pts_c[:, 2])) - 3.0, float(np.max(pts_c[:, 2])) + 3.0
            b_idx = np.flatnonzero(
                hag_ok & ~is_support_pt
                & (xyz[:, 0] >= x_lo) & (xyz[:, 0] <= x_hi)
                & (xyz[:, 1] >= y_lo) & (xyz[:, 1] <= y_hi)
                & (xyz[:, 2] >= z_lo) & (xyz[:, 2] <= z_hi)
            )
            if b_idx.size < int(cfg["min_seed_points_per_curve"]):
                continue
            b_pts = xyz[b_idx]
            rx = b_pts[:, 0] - ox
            ry = b_pts[:, 1] - oy
            s_all = rx * ux + ry * uy
            t_all = -rx * uy + ry * ux
            z_all = b_pts[:, 2]
            in_corr = (s_all >= -0.5) & (s_all <= L_open + 0.5) & (np.abs(t_all) <= half_w)
            b_idx, s_all, t_all, z_all = b_idx[in_corr], s_all[in_corr], t_all[in_corr], z_all[in_corr]

            s_seed = (pts_c[:, 0] - ox) * ux + (pts_c[:, 1] - oy) * uy
            t_seed = -(pts_c[:, 0] - ox) * uy + (pts_c[:, 1] - oy) * ux
            z_seed = pts_c[:, 2]
            fit = fit_catenary_5param(s_seed, t_seed, z_seed, L_open, cfg, rng)
            if fit is None:
                continue
            cm = CatenaryCurveModel(
                curve_id=next_cid,
                span_id=open_span_id,
                support_u=0,
                support_v=0,
                origin_xy=(ox, oy),
                unit_dir_xy=(ux, uy),
                s_min=fit["s_min"],
                s_max=fit["s_max"],
                span_length_m=L_open,
                t0=fit["t0"],
                t1=fit["t1"],
                a=fit["a"],
                b=fit["b"],
                c=fit["c"],
                rmse_m=fit["rmse_m"],
                inlier_count=fit["inlier_count"],
                longitudinal_coverage=fit["longitudinal_coverage"],
                is_guard_wire=False,
                asprs_class=int(ASPRSClass.WIRE_CONDUCTOR),
                mean_wire_prob=float(np.mean(wire_prob[cl_idx])),
                mean_guard_prob=float(np.mean(gn_guard[cl_idx])),
            )
            next_cid += 1
            open_span_id += 1
            curves.append(cm)

            t_pred = cm.t0 + cm.t1 * s_all
            z_pred = eval_catenary_z(s_all, cm.a, cm.b, cm.c)
            dist_3d = np.hypot(t_all - t_pred, z_all - z_pred).astype(np.float32)
            in_env = (dist_3d <= env_r) & (s_all >= 0.0) & (s_all <= L_open)
            if not np.any(in_env):
                continue
            env_local = np.flatnonzero(in_env)
            env_global = b_idx[env_local]
            d_env = dist_3d[env_local]
            w_p = wire_prob[env_global]
            b_p = dales_bldg[env_global]
            v_p = dales_veg[env_global]
            contradicted = (
                ((b_p >= bldg_rej) & (w_p < 0.45) & (d_env > 0.35))
                | ((v_p >= veg_rej) & (w_p < 0.45) & (d_env > 0.35))
            )
            accepted = ~contradicted & (
                (d_env <= 0.35)
                | ((d_env <= core_r) & (w_p >= cand_w_min))
                | ((d_env <= env_r) & (w_p >= 0.45))
            )
            if np.any(accepted):
                acc_global = env_global[accepted]
                acc_dist = d_env[accepted]
                better = acc_dist < best_dist_pt[acc_global]
                upd = acc_global[better]
                upd_d = acc_dist[better]
                best_dist_pt[upd] = upd_d
                curve_id_pt[upd] = cm.curve_id
                wire_asprs_pt[upd] = cm.asprs_class
                prox = np.clip(1.0 - upd_d / max(env_r, 1e-6), 0.0, 1.0)
                wire_score_pt[upd] = np.clip(0.55 * prox + 0.45 * wire_prob[upd], 0.0, 0.99).astype(np.float32)
                abstained_mask[upd] = False

    return CatenaryCorridorResult(
        curve_id_per_point=curve_id_pt,
        wire_asprs_per_point=wire_asprs_pt,
        wire_evidence_score=wire_score_pt,
        abstained_mask=abstained_mask,
        curves=curves,
        diagnostics={
            "n_spans_input": len(spans),
            "n_curves_fitted": len(curves),
            "n_guard_wire_curves": sum(1 for c in curves if c.is_guard_wire),
            "n_conductor_curves": sum(1 for c in curves if not c.is_guard_wire),
            "rejected_fits": rejected_fits,
            "n_points_assigned_wire": int(np.sum(curve_id_pt > 0)),
            "n_points_abstained_in_envelope": int(np.sum(abstained_mask)),
            "synthetic_points_added": 0,
        },
    )


def save_catenary_models_json(
    path: str | Path,
    curves: list[CatenaryCurveModel],
    n_samples_per_curve: int = 25,
) -> Path:
    """Export fitted 3D catenary models separately as JSON + sampled 3D GeoJSON LineStrings."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    features: list[dict[str, Any]] = []
    for c in curves:
        s_grid = np.linspace(max(0.0, c.s_min), min(c.span_length_m, c.s_max), n_samples_per_curve)
        t_grid = c.t0 + c.t1 * s_grid
        z_grid = eval_catenary_z(s_grid, c.a, c.b, c.c)
        ox, oy = c.origin_xy
        ux, uy = c.unit_dir_xy
        xs = ox + s_grid * ux - t_grid * uy
        ys = oy + s_grid * uy + t_grid * ux
        coords = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in zip(xs, ys, z_grid)]
        features.append(
            {
                "type": "Feature",
                "properties": asdict(c),
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )

    payload = {
        "schema": "sptinvisualizer_v8_5_catenary_models",
        "synthetic_points_added_to_las": 0,
        "curve_count": len(curves),
        "curves": [asdict(c) for c in curves],
        "geojson": {"type": "FeatureCollection", "features": features},
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
