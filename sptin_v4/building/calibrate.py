"""Per-file self-calibration of the building voters' thresholds.

Fixed thresholds (e.g. "roof roughness below 2 cm") were picked on one file and break on another
sensor. Here each file calibrates itself from its own clear-cut objects:

* roof anchors: large, right-angled, raised, NOT green candidates  -> surely roofs
* vegetation anchors: clearly green, blobby candidates               -> surely vegetation

The anchors are chosen with clues (colour, size, outline, height) that are independent of the
measures being calibrated (roughness, planarity, facet flatness, normal dispersion). For each measure
the building side of the ramp is widened just enough that this file's clear roofs still score fully as
roofs (never tightened, never pulled towards vegetation), and the voter's strength is scaled by how well
roofs and vegetation separate in THIS file (a measure that does not separate them here votes weakly).

Why not scale by ground noise: measured, Ouistreham ground is ~5 mm noisy and Multan ~18 mm, yet roof
roughness is ~2 cm in both -- dividing by ground noise would have made Ouistreham roofs look 6x too rough.

Falls back to the configured defaults when a file has too few anchors of either kind.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from sptin_v4 import config as C

logger = logging.getLogger("sptin_v4")

# measure column -> (ramp name, True if LOW values mean building)
CALIBRATED = {
    "rough_med": ("roughness", True),
    "plane_res_med": ("planarity", True),
    "pt_planar_frac": ("pt_flat", False),
    "pt_normal_disp": ("pt_disp", True),
}


def _col(c: pd.DataFrame, name: str) -> np.ndarray:
    return c[name].to_numpy(np.float64) if name in c else np.full(len(c), np.nan)


def select_anchors(cands: pd.DataFrame):
    A = C.CALIB
    exg = _col(cands, "exg_rel_mean")
    area = _col(cands, "area_m2")
    rect = _col(cands, "rectilin")
    h = _col(cands, "height_med")
    dales = _col(cands, "dales_bldg")
    roof = (np.nan_to_num(exg, nan=99) <= A["roof_max_exg"]) & (area >= A["roof_min_area"]) \
        & (np.nan_to_num(rect) >= A["roof_min_rectilin"]) & (np.nan_to_num(h) >= A["roof_min_height"])
    veg = (np.nan_to_num(exg, nan=-99) >= A["veg_min_exg"]) & (np.nan_to_num(rect, nan=1) <= A["veg_max_rectilin"])
    # when DALES is available it must not contradict the anchor
    has_d = np.isfinite(dales)
    roof &= ~has_d | (dales >= A["dales_roof_min"])
    veg &= ~has_d | (dales <= A["dales_veg_max"])
    return roof, veg


def calibrate_ramps(cands: pd.DataFrame, modality: str):
    """Returns ({ramp_name: (lo, hi, s_lo, s_hi)}, {ramp_name: strength 0..1}, report dict).

    Thresholds: one-class, from this file's own clear roofs only. The building side of each ramp is
    moved out just far enough that this file's roof anchors (their 80th percentile) still score fully
    as roofs; never tighter than the default, never pulled towards the vegetation anchors (the clear
    vegetation anchors are the extreme cases -- big trees -- and a midpoint towards them let borderline
    shrubs through on Ouistreham). Ramp width is kept.
    Strength: from how far the roof and vegetation anchors are apart in this file (needs both kinds).
    """
    A = C.CALIB
    roof, veg = select_anchors(cands)
    report = {"roof_anchors": int(roof.sum()), "veg_anchors": int(veg.sum()), "measures": {}}
    ramps, strength = {}, {}
    if roof.sum() < A["min_anchors"]:
        report["used"] = False
        logger.info("Self-calibration: too few clear roofs (%d) -> default thresholds", roof.sum())
        return ramps, strength, report
    report["used"] = True
    q = A["roof_quantile"]
    for col, (rname, low_is_bldg) in CALIBRATED.items():
        default = C.BUILDING_RAMPS.get(rname, {}).get(modality)
        x = _col(cands, col)
        r = x[roof & np.isfinite(x)]
        if default is None or len(r) < A["min_anchors"]:
            continue
        lo_d, hi_d, s_lo, s_hi = default
        width = hi_d - lo_d
        if low_is_bldg:                       # building side = lo
            edge = float(np.percentile(r, q))
            lo = max(lo_d, edge)
            ramp_ = (lo, lo + width, s_lo, s_hi)
        else:                                 # building side = hi
            edge = float(np.percentile(r, 100 - q))
            hi = min(hi_d, edge)
            ramp_ = (hi - width, hi, s_lo, s_hi)
        if ramp_[:2] != (lo_d, hi_d):
            ramps[rname] = ramp_
        m = {"roof_edge": round(edge, 4), "ramp": [round(t, 4) for t in ramp_[:2]], "default": [lo_d, hi_d]}
        v = x[veg & np.isfinite(x)]
        if len(v) >= A["min_anchors"]:
            mr, mv = float(np.median(r)), float(np.median(v))
            spread = max(1.4826 * float(np.median(np.abs(np.concatenate([r - mr, v - mv])))), 1e-6)
            right_way = (mr < mv) if low_is_bldg else (mr > mv)
            sep = abs(mv - mr) / spread if right_way else 0.0
            strength[rname] = float(np.clip(sep / A["full_strength_sep"], A["min_strength"], 1.0))
            m.update(veg_med=round(mv, 4), roof_med=round(mr, 4), sep=round(sep, 2), strength=round(strength[rname], 2))
        report["measures"][col] = m
    logger.info("Self-calibration (%d roof / %d veg anchors): %s", roof.sum(), veg.sum(),
                {k: (m["ramp"], m.get("strength", 1.0)) for k, m in report["measures"].items()})
    return ramps, strength, report
