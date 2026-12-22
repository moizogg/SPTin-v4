"""House parts nobody claimed: undecided points beside a house that SPT sees as building -> building.

The building step works on smooth roof pieces seen from above. Dormers, chimneys, gable walls and rough
roof edges can miss it; the vegetation step that follows only knows plant or not plant, so they came out
as high vegetation or unclassified. Runs after wires, towers, poles and fences (their points stay theirs)
and only looks at points still undecided, in drone data, where SPT has proven reliable on trees in this
same file (config SPT_TRUST). A point joins when SPT leans building there, it is not green, and its piece
touches a house already found. Pieces standing alone are only counted in the report.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

from sptin_v4 import config as C
from sptin_v4.context import PipelineContext

logger = logging.getLogger("sptin_v4")


def claim_house_parts(ctx: PipelineContext) -> None:
    from sptin_v4.vegetation.veg_engine import is_green, spt_sure_building
    H = C.HOUSE_PARTS
    rep = {"points": 0, "pieces": 0, "alone_points": 0, "alone_pieces": 0}
    ctx.reports["house_parts"] = rep
    if not H["enabled"] or ctx.modality != "uav_photogrammetry":
        return
    part = ((ctx.labels == C.CLS_UNDECIDED) & ~ctx.is_ground & (np.nan_to_num(ctx.hag, nan=0.0) >= H["min_hag_m"])
            & spt_sure_building(ctx) & ~is_green(ctx))
    if not part.any():
        return
    shape, n_cells = ctx.grid.shape, ctx.grid.shape[0] * ctx.grid.shape[1]
    occ = (np.bincount(ctx.cell[part], minlength=n_cells) > 0).reshape(shape)
    house = (np.bincount(ctx.cell[ctx.labels == C.CLS_BUILDING], minlength=n_cells) > 0).reshape(shape)
    near = ndimage.binary_dilation(house, structure=np.ones((3, 3), bool),
                                   iterations=max(1, int(round(H["touch_m"] / ctx.grid.res))))
    comp, n = ndimage.label(occ, structure=np.ones((3, 3), int))
    touches = np.zeros(n + 1, bool)
    touches[np.unique(comp[near & occ])] = True
    idx = np.flatnonzero(part)
    join = touches[comp.ravel()[ctx.cell[idx]]]
    ctx.labels[idx[join]] = C.CLS_BUILDING
    rep.update(points=int(join.sum()), pieces=int(touches.sum()), alone_points=int((~join).sum()),
               alone_pieces=int(n - touches.sum()))
    logger.info("House parts: %s", rep)
