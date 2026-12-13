# tests/test_phase2.py
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sptin_v4 import config as C
from sptin_v4.io_las import read_las
from sptin_v4.ground_v4 import run_ground
from sptin_v4.features_v4 import compute_point_features
from sptin_v4.rasters import build_rasters
from tools.previews import save_png


def main(path):
    t = time.time()
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    n = ctx.n
    for k, v in ctx.feats.items():
        assert v.shape == (n,), f"feature {k} has wrong shape"
    above = (~ctx.is_ground) & (ctx.hag >= C.ROUGH_MIN_HAG)
    cover = np.isfinite(ctx.feats["rough"][above]).mean()
    assert cover > 0.99, f"roughness missing for {1 - cover:.1%} of above-ground points"
    for k in ("dsm", "ndsm", "rough", "penetration", "step_edge", "jump", "hillshade"):
        assert ctx.rasters[k].shape == ctx.grid.shape, k
    assert ctx.rasters["rgb"].shape == ctx.grid.shape + (3,) if ctx.rgb is not None else True
    print("features:", sorted(ctx.feats.keys()))
    oc = ctx.orig_class
    if (oc == 6).sum() > 1000 and (oc == 5).sum() > 1000:
        print("median rough, reference buildings:", np.nanmedian(ctx.feats["rough"][oc == 6]).round(4))
        print("median rough, reference high veg :", np.nanmedian(ctx.feats["rough"][oc == 5]).round(4))
    o = ctx.out_dir
    save_png(ctx.rasters["hillshade"], f"{o}/phase2_hillshade.png", cmap="gray")
    save_png(ctx.rasters["ndsm"], f"{o}/phase2_ndsm.png", vmin=0, vmax=15)
    save_png(ctx.rasters["rough"], f"{o}/phase2_rough.png", cmap="magma", vmin=0, vmax=0.15)
    save_png(ctx.rasters["step_edge"], f"{o}/phase2_step_edge.png", cmap="gray")
    save_png(ctx.rasters["penetration"], f"{o}/phase2_penetration.png", cmap="magma", vmin=0, vmax=0.5)
    if ctx.rgb is not None:
        plt.imsave(f"{o}/phase2_rgb.png", np.flipud(ctx.rasters["rgb"]))
    print("timings: total seconds =", round(time.time() - t, 1))
    print("PHASE 2 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
