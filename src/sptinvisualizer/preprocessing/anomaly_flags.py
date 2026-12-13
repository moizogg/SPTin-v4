"""Non-destructive anomaly flagging for LiDAR point clouds (Revision 3.1).

Produces a uint8 bitmask of length N without ever deleting or reordering points:
  - bit 0 (1): statistical outlier (SOR)
  - bit 1 (2): low Extended Local Minimum (ELM) outlier
  - bit 2 (4): high isolated outlier
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

ANOMALY_STATISTICAL_OUTLIER = np.uint8(1 << 0)
ANOMALY_LOW_ELM = np.uint8(1 << 1)
ANOMALY_HIGH_ISOLATED = np.uint8(1 << 2)


def compute_anomaly_flags(
    xyz: np.ndarray,
    k: int = 16,
    sor_std_ratio: float = 3.0,
    elm_cell_size: float = 10.0,
    elm_z_threshold: float = 2.0,
) -> np.ndarray:
    """Compute non-destructive uint8 anomaly bitmask for an (N, 3) point cloud.

    Parameters
    ----------
    xyz:
        Array of shape (N, 3) containing XYZ coordinates in metres.
    k:
        Number of nearest neighbours used for statistical outlier and
        local elevation checks.
    sor_std_ratio:
        Standard deviation multiplier above mean k-NN distance for bit 0.
    elm_cell_size:
        XY grid cell size in metres for Extended Local Minimum (ELM) low
        outlier detection (bit 1).
    elm_z_threshold:
        Elevation separation threshold in metres for low ELM (bit 1) and
        high isolated (bit 2) outlier detection.

    Returns
    -------
    np.ndarray
        uint8 array of shape (N,) with bits 0, 1, 2 set for detected anomalies.
        Always preserves original length N and point ordering.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")

    n_points = pts.shape[0]
    flags = np.zeros(n_points, dtype=np.uint8)
    if n_points <= 1:
        return flags

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if sor_std_ratio <= 0.0:
        raise ValueError(f"sor_std_ratio must be > 0, got {sor_std_ratio}.")
    if elm_cell_size <= 0.0:
        raise ValueError(f"elm_cell_size must be > 0, got {elm_cell_size}.")
    if elm_z_threshold <= 0.0:
        raise ValueError(f"elm_z_threshold must be > 0, got {elm_z_threshold}.")

    finite_mask = np.all(np.isfinite(pts), axis=1)
    valid_indices = np.flatnonzero(finite_mask)
    if valid_indices.size <= 1:
        # Non-finite coordinates are flagged as statistical outliers, never deleted.
        flags[~finite_mask] |= ANOMALY_STATISTICAL_OUTLIER
        return flags

    valid_pts = pts[valid_indices]
    n_valid = valid_pts.shape[0]
    k_eff = min(int(k), n_valid - 1)

    # ------------------------------------------------------------------
    # Bit 0: Statistical Outlier (SOR) via k-NN mean distance
    # ------------------------------------------------------------------
    tree = cKDTree(valid_pts)
    dists, nn_idx = tree.query(valid_pts, k=k_eff + 1)
    # Exclude self (column 0)
    nbr_dists = dists[:, 1:]
    nbr_idx = nn_idx[:, 1:]

    mean_dists = np.mean(nbr_dists, axis=1)
    mu = float(np.mean(mean_dists))
    sigma = float(np.std(mean_dists))

    sor_local = np.zeros(n_valid, dtype=bool)
    if sigma > 0.0:
        sor_local = mean_dists > (mu + sor_std_ratio * sigma)

    flags[valid_indices[sor_local]] |= ANOMALY_STATISTICAL_OUTLIER
    flags[~finite_mask] |= ANOMALY_STATISTICAL_OUTLIER

    # ------------------------------------------------------------------
    # Bit 1: Low ELM (Extended Local Minimum) outlier per XY grid cell
    # ------------------------------------------------------------------
    x_min = float(np.min(valid_pts[:, 0]))
    y_min = float(np.min(valid_pts[:, 1]))
    ix = np.floor((valid_pts[:, 0] - x_min) / elm_cell_size).astype(np.int64)
    iy = np.floor((valid_pts[:, 1] - y_min) / elm_cell_size).astype(np.int64)
    ny_stride = int(np.max(iy)) + 1
    cell_keys = ix * ny_stride + iy

    order = np.argsort(cell_keys, kind="mergesort")
    sorted_keys = cell_keys[order]
    boundaries = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_valid]))

    low_elm_local = np.zeros(n_valid, dtype=bool)
    z_valid = valid_pts[:, 2]

    for start, end in zip(starts, ends):
        count = end - start
        if count < 2:
            continue
        cell_pts_idx = order[start:end]
        cell_z = z_valid[cell_pts_idx]
        z_order = np.argsort(cell_z)
        z_sorted = cell_z[z_order]

        # Standard ELM: check whether the lowest point(s) sit more than
        # elm_z_threshold below the next-higher surface reference in the cell.
        if count == 2:
            if (z_sorted[1] - z_sorted[0]) > elm_z_threshold:
                low_elm_local[cell_pts_idx[z_order[0]]] = True
        else:
            # Find the first large upward jump in the bottom portion of the cell
            # (up to 25% of cell points, at least 1) to catch single or tiny
            # clusters of low noise returns without flagging genuine terrain.
            max_low_cluster = max(1, min(3, count // 4))
            ref_idx = None
            for idx_pos in range(max_low_cluster):
                if (z_sorted[idx_pos + 1] - z_sorted[idx_pos]) > elm_z_threshold:
                    ref_idx = idx_pos + 1
                    break
            if ref_idx is not None:
                low_elm_local[cell_pts_idx[z_order[:ref_idx]]] = True

    flags[valid_indices[low_elm_local]] |= ANOMALY_LOW_ELM

    # ------------------------------------------------------------------
    # Bit 2: High isolated outlier
    # ------------------------------------------------------------------
    # A high isolated outlier sits significantly above its local k-NN median Z
    # AND is spatially isolated (either 1-NN distance > elm_z_threshold or
    # statistically isolated in k-NN distance).
    nbr_z = z_valid[nbr_idx]
    local_z_median = np.median(nbr_z, axis=1)
    nn1_dist = nbr_dists[:, 0]

    nn1_med = float(np.median(nn1_dist))
    nn1_mad = float(np.median(np.abs(nn1_dist - nn1_med)))
    nn1_robust_sigma = 1.4826 * nn1_mad
    nn1_iso_thresh = max(elm_z_threshold, nn1_med + sor_std_ratio * max(nn1_robust_sigma, 1e-6))

    high_above_local = z_valid > (local_z_median + elm_z_threshold)
    spatially_isolated = (nn1_dist > nn1_iso_thresh) | (sor_local & (nn1_dist > elm_z_threshold * 0.5))
    high_isolated_local = high_above_local & spatially_isolated

    flags[valid_indices[high_isolated_local]] |= ANOMALY_HIGH_ISOLATED

    return flags
