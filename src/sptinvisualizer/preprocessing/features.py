"""Local PCA geometric feature computation using scipy.spatial.cKDTree."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def compute_pca_features(
    xyz: np.ndarray,
    k: int = 16,
    chunk_size: int = 50_000,
) -> dict[str, np.ndarray]:
    """Compute local k-NN PCA geometric features for an (N, 3) point cloud.

    Parameters
    ----------
    xyz:
        Array of shape (N, 3) containing XYZ coordinates.
    k:
        Number of nearest neighbours (including self) used to form each local
        covariance matrix.
    chunk_size:
        Number of points processed per vectorized covariance batch to bound
        peak memory usage on large point clouds.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with finite ``float32`` arrays:
        - ``linearity``: (N,) in [0, 1]
        - ``planarity``: (N,) in [0, 1]
        - ``scattering``: (N,) in [0, 1]
        - ``verticality``: (N,) in [0, 1]
        - ``normals``: (N, 3) unit normals oriented upward (nz >= 0)
        - ``elevation``: (N,) relative elevation (z - z_min)
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    n_points = pts.shape[0]
    linearity = np.zeros(n_points, dtype=np.float32)
    planarity = np.zeros(n_points, dtype=np.float32)
    scattering = np.zeros(n_points, dtype=np.float32)
    verticality = np.zeros(n_points, dtype=np.float32)
    normals = np.zeros((n_points, 3), dtype=np.float32)
    normals[:, 2] = 1.0
    elevation = np.zeros(n_points, dtype=np.float32)

    if n_points == 0:
        return {
            "linearity": linearity,
            "planarity": planarity,
            "scattering": scattering,
            "verticality": verticality,
            "normals": normals,
            "elevation": elevation,
        }

    finite_mask = np.all(np.isfinite(pts), axis=1)
    valid_idx = np.flatnonzero(finite_mask)
    if valid_idx.size == 0:
        return {
            "linearity": linearity,
            "planarity": planarity,
            "scattering": scattering,
            "verticality": verticality,
            "normals": normals,
            "elevation": elevation,
        }

    valid_pts = pts[valid_idx]
    z_min = float(np.min(valid_pts[:, 2]))
    elevation[valid_idx] = (valid_pts[:, 2] - z_min).astype(np.float32)

    n_valid = valid_pts.shape[0]
    if n_valid < 3:
        return {
            "linearity": linearity,
            "planarity": planarity,
            "scattering": scattering,
            "verticality": verticality,
            "normals": normals,
            "elevation": elevation,
        }

    k_eff = min(int(k), n_valid)
    tree = cKDTree(valid_pts)
    eps = 1e-12

    for start in range(0, n_valid, max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), n_valid)
        batch_pts = valid_pts[start:end]
        _, nn_idx = tree.query(batch_pts, k=k_eff)
        if k_eff == 1:
            nn_idx = nn_idx[:, None]

        # Neighborhood coordinates: (B, k_eff, 3)
        nbrs = valid_pts[nn_idx]
        centered = nbrs - np.mean(nbrs, axis=1, keepdims=True)
        # Covariance matrices: (B, 3, 3)
        cov = np.einsum("bki,bkj->bij", centered, centered) / float(k_eff)

        # Eigenvalues in ascending order: w[:, 0] <= w[:, 1] <= w[:, 2]
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)

        l3 = eigvals[:, 0]
        l2 = eigvals[:, 1]
        l1 = eigvals[:, 2]

        # Normal is eigenvector for smallest eigenvalue l3, oriented upward
        nrm = eigvecs[:, :, 0]
        flip = nrm[:, 2] < 0.0
        nrm[flip] *= -1.0
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        degenerate_nrm = nrm_len[:, 0] <= eps
        nrm[~degenerate_nrm] /= nrm_len[~degenerate_nrm]
        nrm[degenerate_nrm] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        nonzero_l1 = l1 > eps
        denom = np.where(nonzero_l1, l1 + eps, 1.0)
        lin = np.where(nonzero_l1, (l1 - l2) / denom, 0.0)
        pln = np.where(nonzero_l1, (l2 - l3) / denom, 0.0)
        sct = np.where(nonzero_l1, l3 / denom, 0.0)
        vert = 1.0 - np.abs(nrm[:, 2])

        target = valid_idx[start:end]
        linearity[target] = np.clip(lin, 0.0, 1.0).astype(np.float32)
        planarity[target] = np.clip(pln, 0.0, 1.0).astype(np.float32)
        scattering[target] = np.clip(sct, 0.0, 1.0).astype(np.float32)
        verticality[target] = np.clip(vert, 0.0, 1.0).astype(np.float32)
        normals[target] = nrm.astype(np.float32)

    result = {
        "linearity": linearity,
        "planarity": planarity,
        "scattering": scattering,
        "verticality": verticality,
        "normals": normals,
        "elevation": elevation,
    }
    for name, arr in result.items():
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"Non-finite values detected in PCA feature '{name}'.")

    return result
