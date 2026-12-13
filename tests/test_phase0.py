# tests/test_phase0.py
import numpy as np
from sptin_v4 import config as C
from sptin_v4.fuser import logit, ramp, fuse, flag_uncertain, weights_for
from sptin_v4.grid import Grid


def main():
    assert abs(float(logit(np.array([0.5]))[0])) < 1e-6
    assert abs(float(logit(np.array([1.0]))[0]) - C.SCORE_CLIP) < 1e-6
    assert np.isnan(logit(np.array([np.nan]))[0])

    r = ramp(np.array([0.0, 0.02, 0.06, 0.10, 0.5, np.nan]), (0.02, 0.10, 2.0, -2.0))
    assert np.allclose(r[:5], [2.0, 2.0, 0.0, -2.0, -2.0]) and np.isnan(r[5])
    assert ramp(np.array([1.0]), None) is None

    total, contrib = fuse({"a": np.array([1.0, np.nan]), "b": None, "c": np.array([-0.5, 2.0])},
                          {"a": 2.0, "b": 5.0, "c": 1.0}, prior=0.25)
    assert np.allclose(total, [2.25 - 0.5, 2.25])
    assert "b" not in contrib
    unc = flag_uncertain(np.array([0.5, 3.0, 0.2], dtype=np.float32),
                         {"x": np.array([0.5, 2.0, 2.0]), "y": np.array([0.0, 1.0, -1.8])})
    assert unc.tolist() == [True, False, True]

    w = weights_for(C.BUILDING_WEIGHTS, "uav_photogrammetry")
    assert abs(w["dales"] - 0.3) < 1e-9

    rng = np.random.default_rng(0)
    xy = rng.uniform([1000.0, 2000.0], [1010.0, 2005.0], size=(10000, 2))
    z = rng.uniform(0, 10, size=10000)
    g = Grid.from_points(xy, C.GRID_RES_M)
    ix, iy, flat = g.point_cells(xy)
    assert flat.min() >= 0 and flat.max() < g.nx * g.ny
    assert g.shape == (g.ny, g.nx)
    zmax = g.rasterize(z, flat, "max")
    assert np.all(g.sample(zmax, flat) >= z - 1e-5)
    cnt = g.rasterize(z, flat, "count")
    assert int(cnt.sum()) == 10000
    south = xy[:, 1] < 2000.25
    assert np.all(iy[south] == 0), "row 0 must be the south edge"
    print("PHASE 0 PASS")


if __name__ == "__main__":
    main()
