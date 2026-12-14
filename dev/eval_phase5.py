"""Phase 5 on the 3 dev files: counts + pictures (top view of building points, side profiles)."""
import logging, pickle, sys
sys.path[:0] = ["/home/claude/sptin-v4"]
import numpy as np, pandas as pd
logging.basicConfig(level=logging.WARNING)
from dev.truth import CTX, FILES
from sptin_v4 import config as C
from sptin_v4.building.building_engine import decide_buildings
from sptin_v4.building.edge_refine import refine_building_points

DROP = ("total", "is_building", "uncertain", "evidence", "status")


def run(name):
    p = dict((n, pp) for n, pp, _, _ in FILES)[name]
    ctx = pickle.load(open(CTX[name], "rb"))
    d = pd.read_pickle(p)
    ctx.reports.pop("see_through_frac", None)
    keep = [c for c in d.columns if not c.startswith("w_") and c not in DROP]
    decide_buildings(ctx, d[keep].copy())
    ctx.labels = np.zeros(ctx.n, np.uint8)
    refine_building_points(ctx)
    # phase-4 grid assignment for comparison: raised non-ground points in accepted cells
    grid4 = (ctx.rasters["bldg_accepted"].ravel()[ctx.cell] > 0) & ~ctx.is_ground & (ctx.hag >= 0.3)
    b5 = ctx.labels == C.CLS_BUILDING
    print(f"{name}: phase4-grid pts {grid4.sum():,} -> phase5 pts {b5.sum():,} | kept {np.mean(b5[grid4]):.3f} "
          f"of grid pts, added {int((b5 & ~grid4).sum()):,} outside grid | {ctx.reports['phase5']}")
    return ctx


if __name__ == "__main__":
    for n, *_ in FILES:
        ctx = run(n)
        pickle.dump(ctx, open(f"/home/claude/dev_out/{n}_p5.pkl", "wb"))
