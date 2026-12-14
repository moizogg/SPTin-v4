"""Decision score on the dev truth sets: real buildings accepted / non-buildings wrongly accepted, per file."""
import logging
import pickle
import sys

import pandas as pd

sys.path[:0] = ["/home/claude/sptin-v4"]
logging.disable(logging.INFO)
from dev.truth import CTX, FILES  # noqa: E402
from sptin_v4.building.building_engine import decide_buildings  # noqa: E402

DROP = ("total", "is_building", "uncertain", "evidence", "status")
_cache = {}


def evaluate(label=""):
    out, bad = [], 0
    for name, p, roofs, veg in FILES:
        if name not in _cache:
            _cache[name] = (pickle.load(open(CTX[name], "rb")), pd.read_pickle(p))
        ctx, d = _cache[name]
        ctx.reports.pop("see_through_frac", None)
        keep = [c for c in d.columns if not c.startswith("w_") and c not in DROP]
        r = decide_buildings(ctx, d[keep].copy())
        miss = [i for i in roofs if not r.loc[i, "is_building"]]
        fp = [i for i in veg if r.loc[i, "is_building"]]
        bad += len(miss) + len(fp)
        out.append(f"{name}: roofs {len(roofs) - len(miss)}/{len(roofs)} {miss or ''}  false {len(fp)}/{len(veg)} {fp or ''}")
    print(f"[{label}] errors={bad} | " + " | ".join(out))
    return bad


if __name__ == "__main__":
    evaluate("current")
