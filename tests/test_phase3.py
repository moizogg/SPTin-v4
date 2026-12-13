# tests/test_phase3.py
"""Phase 3 test: building-map voter (Overture outlines).

Part A runs offline (polygon rasterization on a synthetic grid).
Part B runs on a real file: downloads/caches outlines, rasterizes them, saves an overlay PNG.

    python -m tests.test_phase3 <input.las|laz>
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sptin_v4.grid import Grid
from sptin_v4.voters.map_voter import build_map_rasters, map_score, rasterize_polygons


def offline_checks():
    s = map_score(np.array([0.0, 0.25, 0.5, 1.0]))
    assert np.allclose(s, [-0.7, 0.65, 2.0, 2.0]), s
    g = Grid.from_points(np.array([[0.0, 0.0], [20.0, 20.0]]), 0.25)
    square = np.array([[2, 2], [12, 2], [12, 12], [2, 12], [2, 2]], float)       # 10 x 10 m
    hole = np.array([[5, 5], [9, 5], [9, 9], [5, 9], [5, 5]], float)             # 4 x 4 m courtyard
    ids = rasterize_polygons([(square, [hole])], g)
    area = (ids > 0).sum() * g.res ** 2
    assert abs(area - (100 - 16)) < 3, area
    _, iy, _ = g.point_cells(np.array([[7.0, 3.0]]))
    assert ids[iy[0], int((7.0 - g.x0) / g.res)] == 1, "south part of the square must be inside (row 0 = south)"
    print("offline checks OK (rasterized area %.1f m2, expected 84)" % area)


def main(path):
    offline_checks()
    from sptin_v4.io_las import read_las
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.rasters import build_rasters

    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    ok = build_map_rasters(ctx)
    print("map status:", ctx.reports.get("map_status"), "| outlines:", ctx.reports.get("map_n_buildings"),
          "| cache:", ctx.reports.get("map_cache"))
    if ok:
        m = ctx.rasters["map_inside"]
        assert m.shape == ctx.grid.shape and m.dtype == np.uint8
        print(f"share of the area inside (buffered) outlines: {m.mean():.1%}")
        fig, ax = plt.subplots(figsize=(12, 12))
        if "rgb" in ctx.rasters:
            ax.imshow(np.flipud(ctx.rasters["rgb"]))
        else:
            ax.imshow(np.flipud(ctx.rasters["hillshade"]), cmap="gray")
        ax.contour(np.flipud((ctx.rasters["map_id"] > 0).astype(float)), [0.5], colors="red", linewidths=0.7)
        ax.axis("off")
        out = os.path.join(ctx.out_dir, "phase3_map_overlay.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)
    saved = ctx.crs
    ctx.crs = None
    assert build_map_rasters(ctx) is False, "must abstain without a CRS"
    ctx.crs = saved
    print("PHASE 3 PASS" if ok else "PHASE 3 PASS (voter abstained - see map status above)")


if __name__ == "__main__":
    main(sys.argv[1])
