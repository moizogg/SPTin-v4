# tests/test_phase2b.py
import sys
import numpy as np
from sptin_v4 import config as C
from sptin_v4.io_las import read_las, unit_factors
from sptin_v4.ground_v4 import run_ground
from sptin_v4.features_v4 import compute_point_features
from sptin_v4.rasters import build_rasters
from tools.previews import save_png


def unit_checks():
    from pyproj import CRS
    fx, fz = unit_factors(CRS.from_epsg(2263))      # New York State Plane, US survey feet
    assert abs(fx - 0.3048006) < 1e-5, fx
    fx, fz = unit_factors(CRS.from_epsg(2154))      # French Lambert-93, metres
    assert abs(fx - 1.0) < 1e-9 and abs(fz - 1.0) < 1e-9
    assert unit_factors(None) == (1.0, 1.0)
    print("unit checks OK")


def main(path):
    unit_checks()
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    r = ctx.reports
    print(f"units xy={ctx.xy_unit_factor} z={ctx.z_unit_factor} | density={r['density_pts_m2']:.1f} pts/m2 "
          f"| grid={r['grid_res_m']} m | rough voxel={r['rough_voxel_m']} m")
    assert C.GRID_RES_MIN_M <= ctx.grid.res <= C.GRID_RES_MAX_M
    mr = ctx.feats["multi_return"]
    if np.isfinite(mr).any():
        vals = mr[np.isfinite(mr)]
        assert vals.min() >= 0 and vals.max() <= 1
        assert len(np.unique(np.round(vals, 3))) > 10, "multi_return must be a local share, not 0/1"
    rough = ctx.feats["rough"]
    smooth = (rough < 0.02) & (ctx.hag > 2)
    bumpy = (rough > 0.08) & (ctx.hag > 2)
    for name, m in (("smooth (roof-like)", smooth), ("rough (tree-like)", bumpy)):
        if m.sum() > 1000:
            print(f"{name:20s} n={m.sum():>9,} | scattering median={np.nanmedian(ctx.feats['scattering'][m]):.4f} "
                  f"| multi_return median={np.nanmedian(mr[m]):.3f}"
                  + (f" | texture_rel median={np.nanmedian(ctx.feats['texture_rel'][m]):.2f}" if "texture_rel" in ctx.feats else ""))
    o = ctx.out_dir
    if "multi_return" in ctx.rasters:
        save_png(ctx.rasters["multi_return"], f"{o}/phase2b_multi_return.png", cmap="magma", vmin=0, vmax=0.5)
    if "texture_rel" in ctx.rasters:
        save_png(ctx.rasters["texture_rel"], f"{o}/phase2b_texture_rel.png", cmap="magma", vmin=-1, vmax=4)
    print("PHASE 2b PASS")


if __name__ == "__main__":
    main(sys.argv[1])
