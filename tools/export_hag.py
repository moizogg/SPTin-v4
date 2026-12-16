"""Save every point's height above OUR ground (PDAL SMRF, adaptive slope) for the DALES runner.

    /content/pdal_env/bin/python -m tools.export_hag input.las [--out-dir DIR]
Writes <out-dir>/<stem>_hag_f32.npy (N,) float32, metres, same point order as the file.
run_dales.py picks it up automatically and uses it instead of SPT's one-plane-per-tile ground,
which on sloping terrain makes the same building look tall in one tile and short in the next.
"""
import argparse
import logging
import os

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--out-dir", default=None, help="default: <cache>/experts")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las

    from sptin_v4 import config as C
    if a.out_dir is None:
        a.out_dir = os.path.join(C.CACHE_ROOT, "experts")
    ctx = read_las(a.las)
    run_ground(ctx)
    hag = np.nan_to_num(np.asarray(ctx.hag, dtype=np.float32), nan=0.0)   # metres
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{ctx.stem}_hag_f32.npy")
    np.save(out, hag.astype(np.float32))
    print(f"saved {out}  ({len(hag):,} points; ground fraction {ctx.is_ground.mean():.3f}; "
          f"SMRF slope {ctx.reports.get('smrf_slope')}; HAG p50/p99 {np.percentile(hag, 50):.2f}/{np.percentile(hag, 99):.2f} m)")


if __name__ == "__main__":
    main()
