"""Check page and answers, without any real file:  python -m tests.test_check_buildings

A made-up result with two doubtful objects goes through the page data and back into the LAZ, as one file and as two tiles.
"""
import json
import os
import re
import tempfile

import laspy
import numpy as np

from sptin_v4 import config as C
from sptin_v4.building import object_judge as oj
from sptin_v4.building.doubts import FILE, save_doubts
from sptin_v4.context import PipelineContext
from tests.test_object_judge import scene
from tools import check_buildings as cb


def result(d, name, xyz, cls):
    las = laspy.LasData(laspy.LasHeader(point_format=7, version="1.4"))
    las.header.scales, las.header.offsets = [.001] * 3, np.floor(xyz.min(0))
    las.x, las.y, las.z = xyz.T
    las.classification = cls
    f = os.path.join(d, name)
    las.write(f)
    return f, np.asarray(laspy.read(f).xyz)


def main():
    X, p, E, house, tree = scene(np.random.default_rng(0))
    # the result has them the wrong way round: the tree is a building, the house is a tree
    cls = np.where(tree, 6, np.where(house, 5, 2)).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        laz, xyz = result(d, "cloud_v4.laz", X + [500000.3, 4000000.7, 400], cls)
        ctx = PipelineContext(in_path=laz, stem="cloud", out_dir=d, n=len(xyz), xyz=xyz, offset=np.zeros(3), orig_class=cls,
                              rgb=np.where(tree[:, None], [60, 120, 50], [150, 140, 130]).astype(np.uint8), hag=X[:, 2])
        from sptin_v4.building.building_model import VOX, cells
        inv, cnt = cells(xyz - xyz.min(0), VOX)

        def mean(v):
            return np.column_stack([np.bincount(inv, weights=c) / cnt for c in np.asarray(v, float).T])
        c, q = mean(xyz - xyz.min(0)), mean(p)
        _, _, state = oj.judge(c, q, mean(E), None, oj.load(), C.OBJECT_JUDGE["yes"])
        ctx.judge = {"inv": inv, "p": q, **state}
        assert save_doubts(ctx, cls), ctx.reports
        f = os.path.join(d, FILE)
        page, first, second = cb.make({None: f}, laz)
        data = json.loads(re.search(r"const D=(.*);\n", open(page, encoding="utf-8").read()).group(1))
        print(f"{first} to check, {second} in the second round, page {os.path.getsize(page) / 1e3:.0f} kB")
        assert first == 2 and all(r["l"] and r["n"] > 100 for r in data["items"])
        say = "".join("n" if r["b"] else "y" for r in data["items"])
        code = f"check-{data['key']}-{say}"
        got = np.asarray(laspy.read(cb.apply(laz, code)).classification)
        print(f"house {np.mean(got[house] == 6):.0%} building, tree {np.mean(got[tree] == 6):.0%}")
        assert np.mean(got[house] == 6) > .97 and np.mean(got[tree] == 6) < .03 and (got[~house & ~tree] == 2).all()
        # a no to something beside a house that is a building already leaves the house alone, walls included
        cls3 = np.where(house, 6, np.where(tree, 5, 2)).astype(np.uint8)
        laz3, _ = result(d, "right_v4.laz", X + [500000.3, 4000000.7, 400], cls3)
        ctx.judge = {"inv": inv, "p": q, **state}
        save_doubts(ctx, cls3)
        made = cb.make({None: f}, laz3)
        if made:
            data3 = json.loads(re.search(r"const D=(.*);\n", open(made[0], encoding="utf-8").read()).group(1))
            say3 = "".join("." if r["b"] else "n" for r in data3["items"])
            got3 = np.asarray(laspy.read(cb.apply(laz3, f"check-{data3['key']}-{say3}")).classification)
            print(f"no to {say3.count('n')} other things: {np.mean(got3[house] == 6):.1%} of the house is left")
            assert (got3[house] == 6).all()
        save_doubts(ctx, cls)
        same = np.asarray(laspy.read(cb.apply(laz, f"check-{data['key']}-{'.' * len(say)}")).classification)
        assert (same == cls).all(), "no answers, no change"
        for bad in (f"check-00000000-{say}", "yes"):
            try:
                cb.apply(laz, bad)
            except SystemExit as exc:
                print("refused:", exc)
            else:
                raise AssertionError("a wrong code must be refused")
        # the same cloud seen from two tiles, the border runs through the house: asked once, the answer reaches both halves
        mid = float(np.median(xyz[house, 0]))
        halves = {}
        for i, m in enumerate((xyz[:, 0] < mid + 3, xyz[:, 0] > mid - 3)):
            part = PipelineContext(in_path=laz, stem="t", out_dir=os.path.join(d, str(i)), n=int(m.sum()), xyz=xyz[m], offset=np.zeros(3),
                                   orig_class=cls[m], rgb=ctx.rgb[m], hag=X[m, 2])
            os.makedirs(part.out_dir)
            lo = part.xyz.min(0)
            inv, cnt = cells(part.xyz - lo, VOX)
            q = mean(p[m])
            part.judge = {"inv": inv, "p": q, **oj.judge(mean(part.xyz - lo), q, mean(E[m]), None, oj.load(), C.OBJECT_JUDGE["yes"])[2]}
            assert save_doubts(part, cls[m]), part.reports
            halves[(i, 0)] = os.path.join(part.out_dir, FILE)
        plan = {"x0": mid - 1000, "y0": 0.0, "size": 1000.0, "nx": 2, "ny": 1}
        page2 = cb.make(halves, laz, plan)[0]
        assert open(page2).read() == open(cb.make(dict(reversed(halves.items())), laz, plan)[0]).read(), "the order of the tiles must not matter"
        d2 = json.loads(re.search(r"const D=(.*);\n", open(page2, encoding="utf-8").read()).group(1))
        code2 = f"check-{d2['key']}-" + "".join("n" if r["b"] else "y" for r in d2["items"])
        got2 = np.asarray(laspy.read(cb.apply(laz, code2)).classification)
        print(f"two tiles, {len(d2['items'])} asked: house {np.mean(got2[house] == 6):.0%} building, tree {np.mean(got2[tree] == 6):.0%}")
        assert np.mean(got2[house] == 6) > .95 and np.mean(got2[tree] == 6) < .05
    print("CHECK BUILDINGS PASS")


if __name__ == "__main__":
    main()
