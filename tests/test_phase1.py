# tests/test_phase1.py
import os
import sys
import time
import numpy as np
from sptin_v4 import config as C
from sptin_v4.io_las import read_las
from sptin_v4.ground_v4 import run_ground
from tools.previews import save_png, hillshade


def main(path):
    t = time.time()
    ctx = read_las(path)
    run_ground(ctx)
    n = ctx.n
    assert ctx.xyz.shape == (n, 3) and ctx.xyz.dtype == np.float64
    assert ctx.orig_class.shape == (n,)
    assert ctx.is_ground.shape == (n,) and ctx.is_ground.dtype == bool
    assert ctx.hag.shape == (n,) and not np.isnan(ctx.hag).any()
    assert ctx.cell.shape == (n,)
    assert ctx.modality in C.MODALITIES
    gf = float(ctx.is_ground.mean())
    assert 0.05 <= gf <= 0.95, f"ground fraction {gf:.3f} looks wrong"
    print(f"points={n:,} modality={ctx.modality} crs={'yes' if ctx.crs is not None else 'NO'}")
    print(f"ground source={ctx.reports['ground_source']} ground={gf:.1%}")
    print("HAG percentiles 1/50/99:", np.percentile(ctx.hag, [1, 50, 99]).round(2))
    print(f"points with HAG < {C.NOISE_LOW_HAG} m: {np.mean(ctx.hag < C.NOISE_LOW_HAG):.3%}")
    os.makedirs(ctx.out_dir, exist_ok=True)
    save_png(hillshade(ctx.rasters["dtm"], ctx.grid.res), f"{ctx.out_dir}/phase1_dtm_hillshade.png", cmap="gray")
    hagmax = ctx.grid.rasterize(ctx.hag, ctx.cell, "max")
    save_png(hagmax, f"{ctx.out_dir}/phase1_hag_max.png", cmap="viridis", vmin=0, vmax=15)
    print(f"seconds={time.time() - t:.1f}")
    print("PHASE 1 PASS")


if __name__ == "__main__":
    main(sys.argv[1])
