"""Top-view rendering of RGB point clouds (shared by the image-model voters)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def render_ortho(xyz: np.ndarray, rgb: np.ndarray, res: float, fill_px: int = 3):
    """Top-most point per pixel -> RGB image (H, W, 3) uint8 (row 0 = north), pixel index per point,
    and the grid origin. Empty pixels within fill_px of a filled one take its colour; others are black."""
    x0, y1 = xyz[:, 0].min(), xyz[:, 1].max()
    col = ((xyz[:, 0] - x0) / res).astype(np.int64)
    row = ((y1 - xyz[:, 1]) / res).astype(np.int64)
    H, W = int(row.max()) + 1, int(col.max()) + 1
    pix = row * W + col
    order = np.lexsort((xyz[:, 2], pix))               # by pixel, then height: last = top point
    last = np.r_[pix[order][1:] != pix[order][:-1], True]
    top = order[last]
    img = np.zeros((H * W, 3), np.uint8)
    have = np.zeros(H * W, bool)
    img[pix[top]] = rgb[top]
    have[pix[top]] = True
    img, have = img.reshape(H, W, 3), have.reshape(H, W)
    if fill_px > 0 and not have.all():
        d, (ri, ci) = ndimage.distance_transform_edt(~have, return_indices=True)
        near = (~have) & (d <= fill_px)
        img[near] = img[ri[near], ci[near]]
    return img, pix, (x0, y1, H, W)


def terrain_hag(xyz: np.ndarray, is_ground: np.ndarray, cell: float = 1.0) -> np.ndarray:
    """Height above the lowest ground point per cell (holes filled from the nearest ground cell)."""
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    ci = ((xyz[:, 0] - x0) / cell).astype(np.int64)
    ri = ((xyz[:, 1] - y0) / cell).astype(np.int64)
    H, W = int(ri.max()) + 1, int(ci.max()) + 1
    dtm = np.full(H * W, np.inf)
    g = np.flatnonzero(is_ground)
    np.minimum.at(dtm, ri[g] * W + ci[g], xyz[g, 2])
    dtm = dtm.reshape(H, W)
    miss = ~np.isfinite(dtm)
    if miss.all():
        return xyz[:, 2] - xyz[:, 2].min()
    if miss.any():
        _, (rr, cc) = ndimage.distance_transform_edt(miss, return_indices=True)
        dtm = dtm[rr, cc]
    return xyz[:, 2] - dtm[ri, ci]
