"""Ground check: where did PDAL put the ground, and how high is everything above it?

    python -m tools.diag_ground input.las
Saves <out>/ground_check.png: colour image | height above ground (with ground points marked).
"""
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def sweep(path, settings):
    """Run SMRF with several (window, scalar) settings; one height-above-ground panel per setting."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    from sptin_v4 import config as C
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.features_v4 import compute_point_features

    fig, ax = plt.subplots(1, len(settings), figsize=(6 * len(settings), 6.4))
    out_dir = None
    for a, (win, scal, slope) in zip(np.atleast_1d(ax), settings):
        C.SMRF_WINDOW_M, C.SMRF_SCALAR, C.SMRF_SLOPE = float(win), float(scal), float(slope)
        ctx = read_las(path)
        run_ground(ctx)
        compute_point_features(ctx)
        build_rasters(ctx)
        out_dir = ctx.out_dir
        frac = float(ctx.is_ground.mean())
        nd = ctx.rasters["ndsm"]
        print(f"window={win:>5} scalar={scal:<5} slope={slope:<5} ground={frac:.3f}  cells>=2m: {np.mean(nd >= 2):.3f}")
        a.imshow(np.flipud(np.clip(nd, 0, 6)), cmap="magma", vmin=0, vmax=6)
        a.set_title(f"SMRF slope {slope}, window {win} m, scalar {scal}: ground {frac:.0%}", fontsize=9)
        a.axis("off")
    out = os.path.join(out_dir, "ground_sweep.png")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print("saved", out)


def main(path):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from sptin_v4 import config as C
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters

    print(f"GROUND_METHOD={C.GROUND_METHOD} SMRF_WINDOW_M={C.SMRF_WINDOW_M}")
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    keys = ("terrain_slope", "smrf_slope", "ground_source", "ground_backend", "ground_smrf_fraction", "ground_csf_fraction", "grid_res_m")
    print({k: ctx.reports.get(k) for k in keys}, "ground fraction:", round(float(ctx.is_ground.mean()), 3))
    R = ctx.rasters
    gcells = np.zeros(ctx.grid.shape[0] * ctx.grid.shape[1], bool)
    gcells[ctx.cell[ctx.is_ground]] = True
    gcells = gcells.reshape(ctx.grid.shape)
    fig, ax = plt.subplots(1, 2, figsize=(18, 9))
    if "rgb" in R:
        ax[0].imshow(np.flipud(R["rgb"]))
    else:
        ax[0].imshow(np.flipud(R["hillshade"]), cmap="gray")
    ax[0].set_title("colour")
    im = ax[1].imshow(np.flipud(np.clip(R["ndsm"], 0, 8)), cmap="magma")
    ax[1].contour(np.flipud(gcells.astype(float)), [0.5], colors="cyan", linewidths=0.3)
    ax[1].set_title("height above ground (m); cyan outline = cells with ground points")
    plt.colorbar(im, ax=ax[1], fraction=0.04)
    for a in ax:
        a.axis("off")
    out = os.path.join(ctx.out_dir, "ground_check.png")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--sweep":
        sweep(sys.argv[1], [(40, 1.25, 0.15), (60, 1.25, 0.08), (60, 1.25, 0.05), (60, 1.25, 0.03)])
    else:
        main(sys.argv[1])
