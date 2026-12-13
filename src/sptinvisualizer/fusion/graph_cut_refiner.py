"""Universal V3.1 3D Edge-Aware Superpoint Graph-Cut (Bilateral Potts MRF) Refiner.

Replaces uniform kNN probability blurring with physically weighted 3D bilateral
graph-cut propagation over non-ground points:
- Spatial proximity (sigma_d = 0.85m)
- 3D surface normal alignment (sigma_n = 0.14): strong across planar/pitched roofs,
  sharp cut at roof-to-tree and roof-to-wall discontinuities.
- Elevation continuity (sigma_z = 0.45m): cuts across roof-edge height drops.
- Visible ExG color continuity (sigma_exg = 0.06): cuts instantly where a non-green
  roof/wall touches a green tree crown.

Runs in O(N log N) using vectorized NumPy + single-thread cKDTree (fork-safe).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def refine_probabilities_graph_cut(
    xyz: np.ndarray,
    normals: np.ndarray,
    non_ground_mask: np.ndarray,
    bldg_prob: np.ndarray,
    veg_prob: np.ndarray,
    exg: np.ndarray | None = None,
    k: int = 10,
    n_iters: int = 4,
    smooth_lambda: float = 0.52,
    sigma_d: float = 0.85,
    sigma_n: float = 0.14,
    sigma_z: float = 0.45,
    sigma_exg: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Run edge-aware bilateral Potts/CRF mean-field refinement on (bldg_prob, veg_prob).

    Returns refined `(bldg_out, veg_out)` arrays of shape `(N,)` float32.
    """
    bldg_out = np.asarray(bldg_prob, dtype=np.float32).copy()
    veg_out = np.asarray(veg_prob, dtype=np.float32).copy()

    ng_idx = np.flatnonzero(non_ground_mask)
    m = ng_idx.size
    if m <= k or k < 3 or n_iters < 1:
        return bldg_out, veg_out

    pts = np.asarray(xyz[ng_idx], dtype=np.float64)
    nrm = np.asarray(normals[ng_idx], dtype=np.float32)

    # Single-thread cKDTree query (fork-safe inside multi-process tile pools)
    tree = cKDTree(pts)
    dists, nbrs = tree.query(pts, k=k, workers=1)  # (M, k)
    dists_f = dists.astype(np.float32, copy=False)

    # 1. Spatial affinity
    inv_2sd2 = np.float32(0.5 / (sigma_d * sigma_d))
    w = np.exp(-(dists_f * dists_f) * inv_2sd2)

    # 2. Normal-angle affinity: |n_i . n_j| in [0, 1] -> cut across normal discontinuities
    n_i = nrm[:, None, :]              # (M, 1, 3)
    n_j = nrm[nbrs]                    # (M, k, 3)
    ndot = np.abs(np.sum(n_i * n_j, axis=2))
    ndiff = np.maximum(np.float32(0.0), np.float32(1.0) - ndot)
    inv_2sn2 = np.float32(0.5 / (sigma_n * sigma_n))
    w *= np.exp(-(ndiff * ndiff) * inv_2sn2)

    # 3. Elevation continuity: cut across sharp Z jumps (e.g. roof eave vs lower bush)
    z_ng = pts[:, 2].astype(np.float32)
    dz = z_ng[:, None] - z_ng[nbrs]
    inv_2sz2 = np.float32(0.5 / (sigma_z * sigma_z))
    w *= np.exp(-(dz * dz) * inv_2sz2)

    # 4. ExG color continuity: cut instantly where grey roof/wall touches green tree
    if exg is not None and exg.shape[0] == bldg_out.shape[0]:
        exg_ng = np.asarray(exg[ng_idx], dtype=np.float32)
        dexg = exg_ng[:, None] - exg_ng[nbrs]
        inv_2se2 = np.float32(0.5 / (sigma_exg * sigma_exg))
        w *= np.exp(-(dexg * dexg) * inv_2se2)

    # Keep self-weight = 0.0 during neighbor message pass, normalize neighbor weights
    w[:, 0] = 0.0
    w_sum = np.sum(w, axis=1, keepdims=True)
    has_nbr = w_sum[:, 0] > 1e-5
    w_norm = np.where(has_nbr[:, None], w / np.maximum(w_sum, np.float32(1e-6)), np.float32(0.0))

    # Unary anchor + iterative edge-aware message passing (Potts MRF mean-field)
    u_b = bldg_out[ng_idx].copy()
    u_v = veg_out[ng_idx].copy()
    q_b = u_b.copy()
    q_v = u_v.copy()

    lam = np.float32(np.clip(smooth_lambda, 0.05, 0.85))
    one_m_lam = np.float32(1.0 - lam)
    eff_lam = np.where(has_nbr, lam, np.float32(0.0))
    eff_one_m = np.float32(1.0) - eff_lam

    for _ in range(n_iters):
        msg_b = np.sum(w_norm * q_b[nbrs], axis=1)
        msg_v = np.sum(w_norm * q_v[nbrs], axis=1)
        q_b = eff_one_m * u_b + eff_lam * msg_b
        q_v = eff_one_m * u_v + eff_lam * msg_v

    bldg_out[ng_idx] = np.clip(q_b, 0.0, 1.0)
    veg_out[ng_idx] = np.clip(q_v, 0.0, 1.0)
    return bldg_out, veg_out
