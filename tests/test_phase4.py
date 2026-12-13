# tests/test_phase4.py
"""Phase 4 test: building candidates + building decision (all voters + log-odds fuser).

    python -m tests.test_phase4 <input.las|laz>

Writes to OUT_ROOT/<stem>/: buildings_overlay.png (red = building, cyan = rejected candidate,
yellow = candidate id and total score), building_candidates.csv, building_uncertain.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

from sptin_v4.building.building_engine import decide_buildings
from sptin_v4.building.candidates import find_candidates
from tools.previews import candidates_overlay


def check_and_report(ctx, cands: pd.DataFrame) -> None:
    lab = ctx.rasters["cand_label"]
    assert lab.shape == ctx.grid.shape
    assert len(cands) == int(lab.max())
    for col in ("total", "is_building", "uncertain", "rough_med", "min_width_m", "step_frac"):
        assert col in cands.columns, col
    print(f"voters used: {ctx.reports['building_voters']}")
    print(f"candidates={len(cands)}  buildings={int(cands.is_building.sum())}  uncertain={int(cands.uncertain.sum())}")
    if "status" in cands:
        print("status:", cands["status"].value_counts().to_dict())
    acc = cands[cands.is_building]
    print(f"accepted building area: {acc.area_m2.sum():,.0f} m2; smallest accepted: {acc.area_m2.min():.1f} m2")
    w = [c for c in cands.columns if c.startswith("w_")]
    show = cands[cands.uncertain].reindex(cands.loc[cands.uncertain, "total"].abs().sort_values().index).head(12)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nmost uncertain candidates:")
        print(show[["cx", "cy", "area_m2"] + w + ["total"]].round(2).to_string())
    out = os.path.join(ctx.out_dir, "buildings_overlay.png")
    candidates_overlay(ctx, cands, out)
    print("saved", out)


def run_from_ctx(ctx) -> pd.DataFrame:
    """Phase 4 on a context that already has ground, features, rasters and voters."""
    cands = decide_buildings(ctx, find_candidates(ctx))
    check_and_report(ctx, cands)
    return cands


def main(path):
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters

    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    print("map:", build_map_rasters(ctx), ctx.reports.get("map_status"))
    print("dales:", run_dales(ctx), ctx.reports.get("dales_status"))
    print("flair:", run_flair(ctx), ctx.reports.get("flair_status"))
    run_from_ctx(ctx)
    print("PHASE 4 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
