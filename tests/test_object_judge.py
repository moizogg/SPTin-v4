"""Object judge and building map, without any file or network:  python -m tests.test_object_judge

A house and a smooth tree of the same size stand in a meadow, and the building model is made to believe both are buildings.
"""
import os
import tempfile

import numpy as np

from sptin_v4 import config as C
from sptin_v4.building import object_judge as oj
from sptin_v4.voters import map_voter as mv


def scene(rng, n=160):
    """0.25 m cells: a 10 x 8 m house with a pitched roof, a round tree crown 10 m wide."""
    x, y = (v.ravel() * .25 for v in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    house = (x > 5) & (x < 15) & (y > 5) & (y < 13)
    d = np.hypot(x - 28, y - 26)
    tree = d < 5
    bumps = .25 * np.sin(x * 2.1) * np.cos(y * 1.7)
    z = np.where(house, 6 - .5 * np.abs(y - 9), np.where(tree, 2 + 5 * np.sqrt(np.maximum(1 - (d / 5.2) ** 2, 0)) + bumps, 0))
    z += rng.normal(0, .02, len(z))
    up = house | tree
    p = np.where(up[:, None], np.where(house[:, None], [.02, .08, .85, .05], [.02, .4, .53, .05]), [.9, .05, .02, .03])
    green = np.where(house, -.05, .25) + rng.normal(0, .02, len(z))
    E = np.column_stack([green, np.full(len(z), .4), np.full(len(z), .03), np.full(len(z), .03), z, np.where(house, .85, .6)])
    return np.column_stack([x, y, z]), p.astype(np.float32), E.astype(np.float32), house, tree


def main():
    rng = np.random.default_rng(0)
    X, p, E, house, tree = scene(rng)
    models = oj.load()
    for name, outline in (("no map", None), ("map", np.zeros((80, 80), bool))):
        if outline is not None:
            outline[6:26, 8:24] = True                              # the house, drawn 2 m to one side and 1 m to the other
        yes, rep, _ = oj.judge(X, p, E, outline, models, C.OBJECT_JUDGE["yes"])
        print(f"{name}: house {yes[house].mean():.0%}, tree {yes[tree].mean():.0%}, {rep}")
        assert yes[house].mean() > .95 and yes[tree].mean() < .05 and not yes[~house & ~tree].any()
        assert outline is None or rep["map_moved_m"] == [2.0, 1.0], "the outline must move onto the house"
    # a download of a bigger area is used again, a different place is not, a missing tool is reported
    with tempfile.TemporaryDirectory() as d:
        keep, C.MAP_CACHE_DIR = C.MAP_CACHE_DIR, d
        try:
            big = os.path.join(d, "8.00000_47.00000_8.10000_47.10000.parquet")
            open(big, "wb").write(b"x")
            assert mv.fetch_outlines(8.02, 47.02, 8.05, 47.05) == (big, "hit")
            assert mv._saved(8.05, 47.05, 8.2, 47.08) is None
        finally:
            C.MAP_CACHE_DIR = keep
    print("OBJECT JUDGE PASS")


if __name__ == "__main__":
    main()
