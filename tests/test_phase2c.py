# tests/test_phase2c.py
import sys
import numpy as np
from sptin_v4 import config as C
from sptin_v4.io_las import read_las, unit_factors
from sptin_v4.ground_v4 import run_ground
from sptin_v4.features_v4 import compute_point_features
from sptin_v4.rasters import build_rasters
from tools.previews import save_png


def static_checks():
    assert C.REQUIRE_PDAL_GROUND is True
    assert C.EXG_REF_GROUND_PCTL == 40.0 and C.CAND_GROW_M == 0.5 and C.RIBBON_MAX_WIDTH_M == 2.5
    for mod in C.MODALITIES:
        assert C.BUILDING_RAMPS["min_width"][mod] == (1.2, 2.0, -3.0, 0.0)
        assert "texture" in C.BUILDING_RAMPS and "texture" in C.VEG_RAMPS
        assert "texture" in C.BUILDING_WEIGHTS and "texture" in C.VEG_WEIGHTS
    from pyproj import CRS
    fx, _ = unit_factors(CRS.from_epsg(2263))      # New York State Plane, US survey feet
    assert abs(fx - 0.3048006) < 1e-5, fx
    fx, fz = unit_factors(CRS.from_epsg(2154))      # French Lambert-93, metres
    assert abs(fx - 1.0) < 1e-9 and abs(fz - 1.0) < 1e-9
    assert unit_factors(None) == (1.0, 1.0)
    print("static checks OK")


def main(path):
    static_checks()
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    r = ctx.reports
    print("ground backend:", r.get("ground_backend"))
    print(f"units xy={ctx.xy_unit_factor} z={ctx.z_unit_factor} | density={r['density_pts_m2']:.1f} pts/m2 "
          f"| grid={r['grid_res_m']} m | rough voxel={r['rough_voxel_m']} m")
    assert C.GRID_RES_MIN_M <= ctx.grid.res <= C.GRID_RES_MAX_M
    mr = ctx.feats["multi_return"]
    if np.isfinite(mr).any():
        vals = mr[np.isfinite(mr)]
        assert vals.min() >= 0 and vals.max() <= 1
        assert len(np.unique(np.round(vals, 3))) > 10, "multi_return must be a local share, not 0/1"
    rough = ctx.feats["rough"]
    groups = {"rough (tree-like)": (rough > 0.08) & (ctx.hag > 2), "smooth (roof-like)": (rough < 0.02) & (ctx.hag > 2)}
    for name, m in groups.items():
        if m.sum() > 1000:
            line = (f"{name:20s} n={m.sum():>9,} | scattering={np.nanmedian(ctx.feats['scattering'][m]):.4f}"
                    f" | multi_return={np.nanmedian(mr[m]):.3f}")
            if "exg_rel" in ctx.feats:
                line += f" | exg_rel={np.nanmedian(ctx.feats['exg_rel'][m]):.2f}"
            if "texture_rel" in ctx.feats:
                line += f" | texture_rel={np.nanmedian(ctx.feats['texture_rel'][m]):.2f}"
            print(line)
    o = ctx.out_dir
    save_png(ctx.rasters["penetration"], f"{o}/phase2c_penetration.png", cmap="magma", vmin=0, vmax=0.5)
    if "exg_rel" in ctx.rasters:
        save_png(ctx.rasters["exg_rel"], f"{o}/phase2c_exg_rel.png", cmap="RdYlGn", vmin=-2, vmax=6)
    if "texture_rel" in ctx.rasters:
        save_png(ctx.rasters["texture_rel"], f"{o}/phase2c_texture_rel.png", cmap="magma", vmin=-1, vmax=4)
    print("PHASE 2c PASS")


if __name__ == "__main__":
    main(sys.argv[1])
