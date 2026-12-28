"""The counting of the fixed score, without any file:  python -m tests.test_score_unseen

A meadow with six true buildings; the made-up result has one mistake of every kind, so every number is known beforehand.
"""
import numpy as np

from dev import score_unseen as su


def scene():
    x, y = (v.ravel() * .25 + .1 for v in np.meshgrid(np.arange(400), np.arange(240), indexing="ij"))

    def box(x0, y0, w, h):
        return (x >= x0) & (x < x0 + w) & (y >= y0) & (y < y0 + h)

    truth = np.full(len(x), su.GROUND, np.uint8)
    truth[box(0, 50, 100, 10)] = su.PLANT
    ours = np.zeros(len(x), bool)
    for x0, y0 in ((5, 5), (25, 5), (45, 5), (65, 5), (85, 5)):
        truth[box(x0, y0, 10, 10)] = su.BUILDING
        ours |= box(x0, y0, 10, 10)
    truth[box(5, 40, 3, 3)] = su.BUILDING                 # 9 m2: too small to count
    truth[box(5, 25, 5, 4)] = su.BUILDING                 # a shed of 20 m2, not found at all
    ours &= ~box(25, 5, 4, 5)                             # a hole of 20 m2 at the corner of the second house: 80 % left
    ours &= ~box(45, 5, 10, 6)                            # 60 % of the third is gone: missed, its gap is no hole
    ours &= ~box(65, 5, 10, 1)                            # a strip along the edge of the fourth: 90 %, complete, no hole
    ours |= box(84, 4, 1, 12)                             # an edge 1 m too wide: no false building
    ours |= box(35, 5, 5, 6)                              # a terrace of 30 m2 beside the second house
    ours |= box(30, 52, 6, 6)                             # a tree of 36 m2, alone
    ours |= box(60, 30, 3, 3)                             # 9 m2: too small to count
    truth[box(70, 30, 6, 4)] = su.OPEN                    # a stand without a true class
    ours |= box(70, 30, 6, 4)
    return np.column_stack([x, y]), truth, ours


def main():
    xy, truth, ours = scene()
    r = su.count(xy, truth, ours)
    t = su.total({"scene": r})
    print(t, r["false"], r["open"])
    assert (t["buildings"], t["missed"], t["complete"], t["holes"], t["holes_m2"]) == (6, 2, 3, 1, 20)
    assert [(f["m2"], f["really"], f["joined"]) for f in sorted(r["false"], key=lambda f: f["m2"])] == [(30.0, "ground", True), (36.0, "plants", False)]
    assert [f["m2"] for f in r["open"]] == [24.0]
    perfect = su.count(xy, truth, truth == su.BUILDING)
    assert perfect["overlap"] == 1 and su.total({"scene": perfect})["complete"] == 6 and not perfect["false"]
    said = []
    assert su.compare({"scene": r}, {"scene": perfect}, said.append) == "better" and len(said) == 5, said
    assert su.compare({"scene": perfect}, {"scene": r}, said.append) == "worse"
    assert su.compare({"scene": r}, {"scene": r}, said.append) == "same"
    print("FIXED SCORE PASS")


if __name__ == "__main__":
    main()
