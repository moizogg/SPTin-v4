"""Ground filtering via PDAL SMRF & CSF with return auditing (Revision 3.1).

Uses official PDAL ``filters.smrf`` (default ``returns="last,only"``, configurable)
and ``filters.csf`` when ``pdal`` is installed. Includes a deterministic
NumPy/SciPy morphological/cloth fallback explicitly labelled
``backend_used="scipy_synthetic_fallback"`` for unit testing when PDAL is
unavailable. Never deletes points and never assumes last returns are always ground.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening, minimum_filter


@dataclass
class GroundFilterConfig:
    """Configuration for SMRF and CSF ground filtering."""

    smrf_returns: str = "last,only"
    smrf_slope: float = 0.15
    smrf_window: float = 18.0
    smrf_threshold: float = 0.5
    smrf_scalar: float = 1.25
    smrf_cell: float = 1.0
    csf_returns: str = "last,only"
    csf_resolution: float = 1.0
    csf_rigidness: int = 2
    csf_threshold: float = 0.5
    csf_smooth: bool = True
    csf_step: float = 0.65
    allow_fallback: bool = True


@dataclass
class GroundResult:
    """Outputs and diagnostics from dual-filter ground estimation."""

    smrf_mask: np.ndarray
    csf_mask: np.ndarray
    agreement_mask: np.ndarray
    disagreement_mask: np.ndarray
    return_audit: dict[str, Any] = field(default_factory=dict)
    backend_used: str = "pdal"


def _parse_returns_filter(
    returns_spec: str,
    return_number: np.ndarray | None,
    num_returns: np.ndarray | None,
    n_points: int,
) -> np.ndarray:
    """Build boolean candidate mask for a PDAL-style returns string."""
    if return_number is None or num_returns is None:
        return np.ones(n_points, dtype=bool)

    tokens = {t.strip().lower() for t in returns_spec.split(",") if t.strip()}
    if not tokens or "all" in tokens:
        return np.ones(n_points, dtype=bool)

    rn = np.asarray(return_number)
    nr = np.asarray(num_returns)

    mask = np.zeros(n_points, dtype=bool)
    if "only" in tokens:
        mask |= (rn == 1) & (nr == 1)
    if "first" in tokens:
        mask |= (rn == 1) & (nr > 1)
    if "intermediate" in tokens:
        mask |= (rn > 1) & (rn < nr)
    if "last" in tokens:
        mask |= (rn == nr) & (nr > 1)
    return mask


def audit_return_distribution(
    return_number: np.ndarray | None,
    num_returns: np.ndarray | None,
    smrf_mask: np.ndarray | None = None,
    csf_mask: np.ndarray | None = None,
    n_points: int | None = None,
) -> dict[str, Any]:
    """Audit return metadata distribution without assuming last returns are ground."""
    if return_number is None or num_returns is None:
        total = int(n_points if n_points is not None else (len(smrf_mask) if smrf_mask is not None else 0))
        return {
            "return_metadata_available": False,
            "total_points": total,
            "note": "Return metadata not supplied; all points eligible for ground filtering.",
        }

    rn = np.asarray(return_number)
    nr = np.asarray(num_returns)
    total = int(len(rn))
    if len(nr) != total:
        raise ValueError(
            f"return_number length ({len(rn)}) != num_returns length ({len(nr)})."
        )

    only_mask = (rn == 1) & (nr == 1)
    first_mask = (rn == 1) & (nr > 1)
    inter_mask = (rn > 1) & (rn < nr)
    last_mask = (rn == nr) & (nr > 1)
    last_or_only = only_mask | last_mask
    invalid_mask = (rn < 1) | (nr < 1) | (rn > nr)

    audit: dict[str, Any] = {
        "return_metadata_available": True,
        "total_points": total,
        "only_count": int(np.sum(only_mask)),
        "first_of_many_count": int(np.sum(first_mask)),
        "intermediate_count": int(np.sum(inter_mask)),
        "last_of_many_count": int(np.sum(last_mask)),
        "last_or_only_count": int(np.sum(last_or_only)),
        "invalid_return_count": int(np.sum(invalid_mask)),
        "last_or_only_fraction": float(np.mean(last_or_only)) if total > 0 else 0.0,
    }

    last_only_total = int(np.sum(last_or_only))
    if smrf_mask is not None:
        smrf = np.asarray(smrf_mask, dtype=bool)
        smrf_n = int(np.sum(smrf))
        audit["smrf_ground_count"] = smrf_n
        audit["smrf_ground_in_last_or_only"] = int(np.sum(smrf & last_or_only))
        audit["smrf_ground_in_first_or_intermediate"] = int(np.sum(smrf & (first_mask | inter_mask)))
        audit["last_or_only_non_ground_smrf_fraction"] = (
            float(np.sum(last_or_only & ~smrf) / last_only_total)
            if last_only_total > 0
            else 0.0
        )

    if csf_mask is not None:
        csf = np.asarray(csf_mask, dtype=bool)
        csf_n = int(np.sum(csf))
        audit["csf_ground_count"] = csf_n
        audit["csf_ground_in_last_or_only"] = int(np.sum(csf & last_or_only))
        audit["csf_ground_in_first_or_intermediate"] = int(np.sum(csf & (first_mask | inter_mask)))
        audit["last_or_only_non_ground_csf_fraction"] = (
            float(np.sum(last_or_only & ~csf) / last_only_total)
            if last_only_total > 0
            else 0.0
        )

    return audit


def _run_pdal_ground(
    xyz: np.ndarray,
    return_number: np.ndarray | None,
    num_returns: np.ndarray | None,
    cfg: GroundFilterConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute official PDAL filters.smrf and filters.csf preserving point order."""
    import pdal  # type: ignore[import-not-found]

    n_points = xyz.shape[0]
    dtype_fields = [
        ("X", np.float64),
        ("Y", np.float64),
        ("Z", np.float64),
        ("Classification", np.uint8),
        ("ReturnNumber", np.uint8),
        ("NumberOfReturns", np.uint8),
    ]
    arr = np.zeros(n_points, dtype=dtype_fields)
    arr["X"] = xyz[:, 0]
    arr["Y"] = xyz[:, 1]
    arr["Z"] = xyz[:, 2]
    arr["Classification"] = 1
    if return_number is not None and num_returns is not None:
        arr["ReturnNumber"] = np.clip(np.asarray(return_number), 0, 255).astype(np.uint8)
        arr["NumberOfReturns"] = np.clip(np.asarray(num_returns), 0, 255).astype(np.uint8)
    else:
        arr["ReturnNumber"] = 1
        arr["NumberOfReturns"] = 1

    smrf_stage: dict[str, Any] = {
        "type": "filters.smrf",
        "slope": float(cfg.smrf_slope),
        "window": float(cfg.smrf_window),
        "threshold": float(cfg.smrf_threshold),
        "scalar": float(cfg.smrf_scalar),
        "cell": float(cfg.smrf_cell),
    }
    if return_number is not None and num_returns is not None:
        smrf_stage["returns"] = cfg.smrf_returns

    smrf_pipe = pdal.Pipeline(json.dumps({"pipeline": [smrf_stage]}), arrays=[arr.copy()])
    smrf_pipe.execute()
    smrf_out = smrf_pipe.arrays[0]
    if len(smrf_out) != n_points:
        raise RuntimeError(
            f"PDAL SMRF changed point count from {n_points} to {len(smrf_out)}."
        )
    smrf_mask = np.asarray(smrf_out["Classification"] == 2, dtype=bool)

    csf_stage: dict[str, Any] = {
        "type": "filters.csf",
        "resolution": float(cfg.csf_resolution),
        "rigidness": int(cfg.csf_rigidness),
        "threshold": float(cfg.csf_threshold),
        "smooth": bool(cfg.csf_smooth),
        "step": float(cfg.csf_step),
    }
    if return_number is not None and num_returns is not None:
        csf_stage["returns"] = cfg.csf_returns

    csf_pipe = pdal.Pipeline(json.dumps({"pipeline": [csf_stage]}), arrays=[arr.copy()])
    csf_pipe.execute()
    csf_out = csf_pipe.arrays[0]
    if len(csf_out) != n_points:
        raise RuntimeError(
            f"PDAL CSF changed point count from {n_points} to {len(csf_out)}."
        )
    csf_mask = np.asarray(csf_out["Classification"] == 2, dtype=bool)

    return smrf_mask, csf_mask


def _grid_min_surface(
    xy: np.ndarray,
    z: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, int]:
    """Rasterize minimum Z per XY cell and fill empty cells via nearest valid."""
    x_min = float(np.min(xy[:, 0]))
    y_min = float(np.min(xy[:, 1]))
    x_max = float(np.max(xy[:, 0]))
    y_max = float(np.max(xy[:, 1]))

    nx = max(1, int(np.ceil((x_max - x_min) / cell_size)) + 1)
    ny = max(1, int(np.ceil((y_max - y_min) / cell_size)) + 1)

    ix = np.clip(np.floor((xy[:, 0] - x_min) / cell_size).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((xy[:, 1] - y_min) / cell_size).astype(np.int64), 0, ny - 1)

    grid = np.full((ny, nx), np.inf, dtype=np.float64)
    np.minimum.at(grid, (iy, ix), z)

    valid_cells = np.isfinite(grid)
    if not np.all(valid_cells):
        from scipy.ndimage import distance_transform_edt

        _, nearest_idx = distance_transform_edt(~valid_cells, return_indices=True)
        grid = grid[nearest_idx[0], nearest_idx[1]]

    return grid, ix, iy, x_min, y_min, nx, ny


def _run_scipy_fallback_ground(
    xyz: np.ndarray,
    return_number: np.ndarray | None,
    num_returns: np.ndarray | None,
    cfg: GroundFilterConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic NumPy/SciPy morphological (SMRF-like) & cloth (CSF-like) fallback.

    Strictly intended for unit testing when PDAL is not installed.
    """
    n_points = xyz.shape[0]
    finite_mask = np.all(np.isfinite(xyz), axis=1)

    smrf_candidates = finite_mask & _parse_returns_filter(
        cfg.smrf_returns, return_number, num_returns, n_points
    )
    csf_candidates = finite_mask & _parse_returns_filter(
        cfg.csf_returns, return_number, num_returns, n_points
    )

    smrf_mask = np.zeros(n_points, dtype=bool)
    csf_mask = np.zeros(n_points, dtype=bool)

    # SMRF-inspired progressive morphological opening
    if np.any(smrf_candidates):
        cand_idx = np.flatnonzero(smrf_candidates)
        cand_xyz = xyz[cand_idx]
        cell = max(float(cfg.smrf_cell), 0.25)
        grid, ix, iy, _, _, nx, ny = _grid_min_surface(cand_xyz[:, :2], cand_xyz[:, 2], cell)
        win_cells = max(3, min(int(round(cfg.smrf_window / cell)), max(nx, ny), 15))
        if win_cells % 2 == 0:
            win_cells += 1
        opened = grey_opening(grid, size=(win_cells, win_cells))
        # Estimate local slope magnitude to relax threshold on steeper slopes
        gy, gx = np.gradient(opened, cell)
        local_slope = np.hypot(gx, gy)
        tol = float(cfg.smrf_threshold) + float(cfg.smrf_scalar) * local_slope * cell
        z_surf = opened[iy, ix]
        z_tol = tol[iy, ix]
        is_ground = (cand_xyz[:, 2] - z_surf) <= z_tol
        smrf_mask[cand_idx[is_ground]] = True

    # CSF-inspired smooth inverted-cloth envelope
    if np.any(csf_candidates):
        cand_idx = np.flatnonzero(csf_candidates)
        cand_xyz = xyz[cand_idx]
        res = max(float(cfg.csf_resolution), 0.25)
        grid, ix, iy, _, _, _, _ = _grid_min_surface(cand_xyz[:, :2], cand_xyz[:, 2], res)
        # Minimum filter + Gaussian smoothing approximates cloth stiffness
        cloth = minimum_filter(grid, size=3)
        sigma = max(0.5, float(cfg.csf_rigidness) * 0.75)
        if cfg.csf_smooth:
            cloth = gaussian_filter(cloth, sigma=sigma)
        z_cloth = cloth[iy, ix]
        is_ground = np.abs(cand_xyz[:, 2] - z_cloth) <= float(cfg.csf_threshold)
        # Also include points slightly below the smoothed cloth within threshold
        is_ground |= (cand_xyz[:, 2] <= z_cloth) & ((z_cloth - cand_xyz[:, 2]) <= float(cfg.csf_threshold) * 2.0)
        csf_mask[cand_idx[is_ground]] = True

    return smrf_mask, csf_mask


def run_ground_filtering(
    xyz: np.ndarray,
    return_number: np.ndarray | None = None,
    num_returns: np.ndarray | None = None,
    config: GroundFilterConfig | dict[str, Any] | None = None,
) -> GroundResult:
    """Run dual SMRF + CSF ground filtering and audit return metadata.

    Parameters
    ----------
    xyz:
        Point coordinates of shape (N, 3).
    return_number:
        Optional array of shape (N,) with LAS return numbers.
    num_returns:
        Optional array of shape (N,) with LAS number-of-returns values.
    config:
        Optional ``GroundFilterConfig`` or dict of overrides.

    Returns
    -------
    GroundResult
        Contains ``smrf_mask``, ``csf_mask``, ``agreement_mask``,
        ``disagreement_mask``, ``return_audit``, and ``backend_used``.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {pts.shape}.")

    n_points = pts.shape[0]
    if isinstance(config, GroundFilterConfig):
        cfg = config
    elif isinstance(config, dict):
        cfg = GroundFilterConfig(**config)
    else:
        cfg = GroundFilterConfig()

    if n_points == 0:
        empty = np.zeros(0, dtype=bool)
        return GroundResult(
            smrf_mask=empty,
            csf_mask=empty.copy(),
            agreement_mask=empty.copy(),
            disagreement_mask=empty.copy(),
            return_audit=audit_return_distribution(return_number, num_returns, empty, empty, n_points=0),
            backend_used="pdal" if _is_pdal_available() else "scipy_synthetic_fallback",
        )

    if _is_pdal_available():
        smrf_mask, csf_mask = _run_pdal_ground(pts, return_number, num_returns, cfg)
        backend = "pdal"
    else:
        if not cfg.allow_fallback:
            raise ImportError(
                "PDAL is not installed and GroundFilterConfig.allow_fallback is False."
            )
        smrf_mask, csf_mask = _run_scipy_fallback_ground(pts, return_number, num_returns, cfg)
        backend = "scipy_synthetic_fallback"

    agreement_mask = smrf_mask & csf_mask
    disagreement_mask = smrf_mask ^ csf_mask
    return_audit = audit_return_distribution(
        return_number=return_number,
        num_returns=num_returns,
        smrf_mask=smrf_mask,
        csf_mask=csf_mask,
        n_points=n_points,
    )

    return GroundResult(
        smrf_mask=smrf_mask,
        csf_mask=csf_mask,
        agreement_mask=agreement_mask,
        disagreement_mask=disagreement_mask,
        return_audit=return_audit,
        backend_used=backend,
    )


def _is_pdal_available() -> bool:
    """Return True if the official pdal Python package is importable."""
    try:
        import pdal  # noqa: F401 # type: ignore[import-not-found]
        return True
    except ImportError:
        return False
