"""Voter report card: how well does each per-object measure separate real roofs from vegetation?

AUC per measure and file (1.0 = perfect, 0.5 = useless, <0.5 = points the wrong way), using the
development truth sets in dev/truth.py (visual checks of chips/overlays, not user labels).
"""
import sys

import numpy as np
import pandas as pd

MEASURES = {  # column -> True if HIGH value means building
    "rough_med": False, "plane_res_med": False, "pen": False, "step_frac": True,
    "pt_planar_frac": True, "pt_normal_disp": False, "rectilin": True, "exg_rel_mean": False,
    "texture_rel_mean": False, "min_width_m": True, "height_med": True, "dales_bldg": True,
}


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def card(files, measures=MEASURES):
    rows = {}
    for name, d, roofs, veg in files:
        col = {}
        for m, high_is_bldg in measures.items():
            if m not in d:
                continue
            a = auc(d.loc[roofs, m], d.loc[veg, m])
            col[m] = a if high_is_bldg else (1 - a if np.isfinite(a) else a)
        rows[f"{name} ({len(roofs)}r/{len(veg)}v)"] = col
    t = pd.DataFrame(rows)
    t["worst"] = t.min(axis=1)
    return t.sort_values("worst", ascending=False)


if __name__ == "__main__":
    sys.path[:0] = ["/home/claude/sptin-v4"]
    from dev.truth import FILES
    pd.set_option("display.width", 200)
    print(card([(n, pd.read_pickle(p), r, v) for n, p, r, v in FILES]).round(2).to_string())
