# tools/previews.py
"""PNG preview export and shaded-relief hillshade helpers for SPTinVisualizer V4.0.

All rasters follow rule R13 (row 0 = south edge) and are flipped with ``np.flipud``
before image rendering or top-down gradient shading.
"""

from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger("sptin_v4")


def save_png(
    raster: np.ndarray,
    path: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Save a 2D south-up raster to a north-up PNG image with a colourbar.

    Args:
        raster: 2D array of shape ``(ny, nx)`` with row 0 at the south edge.
        path: Destination PNG file path.
        cmap: Matplotlib colormap name.
        vmin: Optional lower colour-scale limit.
        vmax: Optional upper colour-scale limit.

    Returns:
        None. Writes the PNG file at 150 DPI and closes the figure.
    """
    arr = np.asarray(raster)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D raster for save_png, got shape {arr.shape}")

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    fig, ax = plt.subplots()
    im = ax.imshow(np.flipud(arr), cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax)
    ax.set_axis_off()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.debug("Saved preview PNG: %s", path)


def hillshade(
    dsm: np.ndarray,
    res: float,
    azimuth: float = 315.0,
    altitude: float = 45.0,
) -> np.ndarray:
    """Compute shaded-relief hillshade in ``[0, 1]`` for a south-up elevation raster.

    Args:
        dsm: 2D elevation raster of shape ``(ny, nx)`` in metres (row 0 = south edge).
            NaN cells are filled with ``nanmin(dsm)`` before differentiation.
        res: Grid cell spacing in metres.
        azimuth: Illumination azimuth in degrees clockwise from north.
        altitude: Illumination altitude angle in degrees above horizon.

    Returns:
        Float32 array of shape ``(ny, nx)`` in ``[0, 1]`` with row 0 at the south edge.
    """
    dsm_f = np.asarray(dsm, dtype=np.float64)
    if dsm_f.ndim != 2:
        raise ValueError(f"Expected 2D elevation raster, got shape {dsm_f.shape}")
    if np.isnan(dsm_f).all() or min(dsm_f.shape) < 2:
        return np.zeros(dsm_f.shape, dtype=np.float32)

    fill_val = float(np.nanmin(dsm_f))
    dsm_clean = np.where(np.isnan(dsm_f), fill_val, dsm_f)

    arr = np.flipud(dsm_clean)
    x, y = np.gradient(arr, float(res))
    slope = np.pi / 2.0 - np.arctan(np.sqrt(x * x + y * y))
    aspect = np.arctan2(-x, y)
    az = np.deg2rad(float(azimuth))
    alt = np.deg2rad(float(altitude))
    shaded = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    hs = (shaded + 1.0) / 2.0
    return np.flipud(np.clip(hs, 0.0, 1.0)).astype(np.float32)


CLASS_COLOURS = {
    0: (0, 0, 0), 1: (150, 150, 150), 2: (196, 164, 120), 3: (180, 230, 120),
    4: (90, 180, 60), 5: (20, 110, 30), 6: (220, 40, 40), 20: (255, 150, 0),
    14: (30, 80, 255), 15: (0, 220, 230), 17: (122, 0, 200), 64: (255, 90, 200),
}


def class_preview(ctx, cls, path: str) -> None:
    """Top view coloured by the class of each cell's highest point (north up)."""
    import numpy as np  # noqa: F811
    grid = ctx.grid
    order = np.lexsort((ctx.xyz[:, 2], ctx.cell))
    c_sorted = ctx.cell[order]
    last = np.r_[c_sorted[1:] != c_sorted[:-1], True]
    top_cells = c_sorted[last]
    top_cls = cls[order][last]
    img = np.zeros((grid.nx * grid.ny, 3), np.uint8)
    lut = np.zeros((256, 3), np.uint8)
    for k, v in CLASS_COLOURS.items():
        lut[k] = v
    img[top_cells] = lut[top_cls]
    img = img.reshape(grid.ny, grid.nx, 3)
    plt.imsave(path, np.flipud(img))


def candidates_overlay(ctx, cands, path: str) -> None:
    """Colour image (or hillshade) with accepted buildings in red and rejected candidates in cyan."""
    import numpy as np  # noqa: F811
    R = ctx.rasters
    if "cand_label" not in R:
        return
    acc = (R.get("bldg_accepted", np.zeros(ctx.grid.shape)) > 0).astype(float)
    rej = ((R["cand_label"] > 0) & (acc == 0)).astype(float)
    fig, ax = plt.subplots(figsize=(12, 12))
    if "rgb" in R:
        ax.imshow(np.flipud(R["rgb"]))
    else:
        ax.imshow(np.flipud(R["hillshade"]), cmap="gray")
    ax.contour(np.flipud(acc), [0.5], colors="red", linewidths=0.8)
    ax.contour(np.flipud(rej), [0.5], colors="cyan", linewidths=0.8)
    if cands is not None and len(cands) and len(cands) <= 600:
        for i, r in cands.iterrows():
            col = (r.cx - ctx.grid.x0) / ctx.grid.res
            row = ctx.grid.ny - 1 - (r.cy - ctx.grid.y0) / ctx.grid.res
            ax.text(col, row, f"{i}\n{r.total:+.1f}", color="yellow", fontsize=5, ha="center", va="center")
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explain_at(ctx, cands, x: float, y: float) -> None:
    """Print why the object at map coordinates (x, y) (metres, file CRS) got its building decision."""
    import numpy as np  # noqa: F811
    xm, ym = x * ctx.xy_unit_factor, y * ctx.xy_unit_factor
    _, _, flat = ctx.grid.point_cells(np.array([[xm, ym]]))
    f = int(flat[0])
    R = ctx.rasters
    cid = int(R["cand_label"].ravel()[f]) if "cand_label" in R else 0
    if cid == 0 or cands is None or cid not in cands.index:
        print(f"No building candidate at ({x}, {y}).")
        for k in ("ndsm", "rough", "jump", "exg_rel", "penetration"):
            if k in R:
                print(f"  {k:12s} = {R[k].ravel()[f]:.3f}")
        print("  (candidate seed needs ndsm >= CAND_MIN_HAG, rough <= CAND_SMOOTH_MAX_ROUGH, jump < CAND_SPLIT_JUMP_M)")
        return
    row = cands.loc[cid]
    print(f"Candidate {cid}: {'BUILDING' if row['is_building'] else 'not building'} (total {row['total']:+.2f})")
    for k, v in row.items():
        if isinstance(v, (float, np.floating)):
            print(f"  {k:18s} {v:+.3f}")
