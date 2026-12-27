"""Wire check: is a fitted wire really hanging, or is it a line on a building (ridge, eave, facade top)?

Why: with no laser echoes nothing is recorded under a roof, so its points pass the open-air test, and a
line on any plane scores ~3.3 on the isolation test (shell 2.0 m wide / core 0.6 m wide), below the limit
of 5. False wires then also confirm false towers, so this runs before the tower step.

Rule 1, "surface": beside the line, on either side, 0.3 m steps out to 1.5 m are checked in every piece of
its length (1 m, longer in sparse clouds), on ALL points whatever their label. A piece is attached when the
steps are filled, continuous in height, and hide what is under them: parallel wires close together also
fill the steps, but the ground shows through them. A span attached along half its length is not a wire.

Rule 2, "roof edge": dense wall points right under an edge make it look open to rule 1. Such a span is
dropped when three independent signs agree: what lies beside it is mostly building, its own points are not
line-like, and SPT does not see wire / pole there.

Rule 3, "no sign of a wire" (drone data, only where SPT is reliable in this file): the points are not line-like
and SPT sees no wire or pole at all. Railings and bush tops in one row can pass the curve fit by chance.

Rule 4, "strip" (drone data): a wire in a photo cloud is a thin line. Where the median point is not line-like, the
"wire" is a strip: a gutter, a railing or the arm of a crane, which SPT calls wire. Lines running along a strip go too.

Too few points = no evidence = the span is kept.
"""
from __future__ import annotations

import numpy as np

from sptin_v4 import config as C


def _side_coords(ctx, sp, pts):
    P = ctx.xyz[pts] - sp["o"]
    d = P[:, :2] - sp["c"]
    s = d @ sp["u"]
    lat = d @ np.array([-sp["u"][1], sp["u"][0]])
    a2, a1, a0 = sp["poly"]
    return s, lat, P[:, 2] - (a2 * s * s + a1 * s + a0)


def measure(ctx, sp, index) -> dict:
    """``attached`` (best side) and ``seen_below``, both as shares of the span's pieces."""
    pts = index.corridor(sp["o"], sp, C.WIRE_SUP_STEP_M * (C.WIRE_SUP_STEPS + 1) + 0.5, 0.0, 0.0)
    s, lat, dz = _side_coords(ctx, sp, pts)
    length = sp["smax"] - sp["smin"]
    half = C.WIRE_SUP_STEP_M * (C.WIRE_SUP_STEPS + 1)
    dens = ((np.abs(lat) <= half) & (s >= sp["smin"]) & (s <= sp["smax"])).sum() / (2 * half * length)
    piece = float(np.clip(C.WIRE_SUP_PIECE_MIN_PTS / max(dens * C.WIRE_SUP_STEP_M, 1e-6), 1.0, C.WIRE_SUP_PIECE_MAX_M))
    nb = max(1, int(np.ceil(length / piece)))
    b = np.floor((s - sp["smin"]) / piece).astype(int)
    ok = (b >= 0) & (b < nb)
    pts, s, lat, dz, b = pts[ok], s[ok], lat[ok], dz[ok], b[ok]
    below = np.unique(b[(np.abs(lat) <= C.WIRE_SUP_BELOW_HALF_W_M) & (dz <= -C.WIRE_SUP_BELOW_M)]).size / nb
    best = 0.0
    for side in (1, -1):
        k = np.floor(lat * side / C.WIRE_SUP_STEP_M).astype(int) - 1
        good = np.ones(nb, bool)
        prev = np.zeros(nb)                      # the line itself
        for j in range(C.WIRE_SUP_STEPS):
            # surface height in this step: the point closest in height to the previous step
            m = k == j
            gap = np.abs(dz[m] - prev[b[m]])
            o = np.lexsort((gap, b[m]))
            bb, first = np.unique(b[m][o], return_index=True)
            hit = np.zeros(nb, bool)
            hit[bb] = gap[o][first] <= C.WIRE_SUP_MAX_JUMP_M
            nxt = prev.copy()
            nxt[bb] = dz[m][o][first]
            good &= hit
            if j >= 1:                           # something seen under this step: not a closed surface
                under = np.bincount(b[m][dz[m] < nxt[b[m]] - C.WIRE_SUP_BELOW_M], minlength=nb)
                good &= under <= C.WIRE_SUP_SEEN_MIN_SHARE * np.bincount(b[m], minlength=nb)
            prev = nxt
        best = max(best, float(good.mean()))
    # what the surface beside the line is labelled already (undecided / wire points have no say)
    lab = ctx.labels[pts[(np.abs(lat) > C.WIRE_SUP_STEP_M) & (np.abs(dz) <= C.WIRE_SUP_BELOW_M)]]
    lab = lab[(lab != C.CLS_UNDECIDED) & (lab != C.CLS_WIRE)]
    on = pts[(np.abs(lat) <= C.WIRE_SUP_STEP_M) & (np.abs(dz) <= C.WIRE_SUP_STEP_M)]
    n_bld = int((lab == C.CLS_BUILDING).sum())
    # a handful of building points beside a long line says nothing
    beside = n_bld / lab.size if n_bld >= max(10, 0.1 * on.size) else 0.0
    st = ctx.probs.get("dales_struct") if ctx.probs else None
    lin = float(np.median(np.nan_to_num(ctx.feats["linearity"][on]))) if on.size else 1.0
    spt = float(np.mean(np.nan_to_num(np.asarray(st[on], np.float32)))) if st is not None and on.size else None
    return {"attached": round(best, 2), "seen_below": round(below, 2), "building_beside": round(beside, 2),
            "linearity": round(lin, 2), "spt_wire": None if spt is None else round(spt, 2)}


def decide(m: dict, spt_reliable: bool = False) -> str:
    if m["attached"] >= C.WIRE_SUP_ATTACH_MAX:
        return "surface"
    if (m["building_beside"] >= C.WIRE_EDGE_MIN_BUILDING and m["linearity"] < C.WIRE_EDGE_MAX_LINEARITY
            and (m["spt_wire"] is None or m["spt_wire"] < C.WIRE_EDGE_MAX_SPT)):
        return "roof edge"
    if spt_reliable and m["linearity"] < C.WIRE_EDGE_MAX_LINEARITY and m["spt_wire"] is not None \
            and m["spt_wire"] < C.WIRE_NO_SIGN_MAX_SPT:
        return "no sign of a wire"
    return "wire"


def _along(a: dict, b: dict, free: bool) -> bool:
    """Span ``a`` runs beside span ``b``: same direction, and most of it within WIRE_STRIP_BESIDE_M. Above and below a strip
    in open air (``free``: no building beside it) the reach is WIRE_STRIP_CABLE_M: the cable that holds a crane arm."""
    if abs(float(a["u"] @ b["u"])) < 0.97:
        return False
    s = np.linspace(a["smin"], a["smax"], 20)
    z = a["poly"][0] * s * s + a["poly"][1] * s + a["poly"][2] + a["o"][2] - b["o"][2]
    d = a["o"][:2] + a["c"] + s[:, None] * a["u"] - b["o"][:2] - b["c"]
    t, lat = d @ b["u"], d @ np.array([-b["u"][1], b["u"][0]])
    zb = b["poly"][0] * t * t + b["poly"][1] * t + b["poly"][2]
    up = C.WIRE_STRIP_CABLE_M if free else C.WIRE_STRIP_BESIDE_M
    near = (t >= b["smin"] - 2) & (t <= b["smax"] + 2) & (np.abs(lat) <= C.WIRE_STRIP_BESIDE_M) & (np.abs(z - zb) <= up)
    return float(near.mean()) >= 0.5


def _on_span(ctx, sp, pts, slack: float = 0.02) -> np.ndarray:
    s, lat, dz = _side_coords(ctx, sp, pts)
    lo = sp["smin"] - max(sp["walk"][0], C.WIRE_EXTEND_M) - 0.1
    hi = sp["smax"] + max(sp["walk"][1], C.WIRE_EXTEND_M) + 0.1
    r = C.WIRE_RECRUIT_M + slack
    return (np.abs(lat) <= r) & (np.abs(dz) <= r) & (s >= lo) & (s <= hi)


def check_spans(ctx) -> None:
    """At the end of detect_wires: drop spans that lie on a building, their points become building when the surface
    beside them is mostly building, otherwise undecided again (later stages decide)."""
    spans = getattr(ctx, "wire_spans", None) or []
    if not spans:
        return
    from sptin_v4.wires.wire_engine import _CellIndex
    index = _CellIndex(ctx, np.ones(ctx.n, bool))
    reliable = False
    if ctx.modality == "uav_photogrammetry":
        from sptin_v4.vegetation.veg_engine import spt_tree_trust
        spt_tree_trust(ctx)
        reliable = bool(ctx.reports["spt_tree_trust"]["trusted"])
    kept, dropped, roof, crane, rep = [], [], [], [], []
    found = [measure(ctx, sp, index) for sp in spans]
    verdicts = [decide(m, reliable) for m in found]
    if ctx.modality == "uav_photogrammetry":
        verdicts = ["strip" if v == "wire" and m["linearity"] < C.WIRE_STRIP_MAX_LINEARITY else v for v, m in zip(verdicts, found)]
        strips = [(sp, m["building_beside"] < 0.5) for sp, m, v in zip(spans, found, verdicts) if v == "strip"]
        verdicts = ["beside a strip" if v == "wire" and any(_along(sp, t, f) for t, f in strips) else v
                    for sp, v in zip(spans, verdicts)]
    for sp, m, verdict in zip(spans, found, verdicts):
        out = verdict != "wire"
        (dropped if out else kept).append(sp)
        if out:
            roof.append(m["building_beside"] >= 0.5)
            crane.append("strip" in verdict)
        mid = sp["o"][:2] + sp["c"] + sp["u"] * (sp["smin"] + sp["smax"]) / 2
        rep.append({"x": round(float(mid[0]), 1), "y": round(float(mid[1]), 1),
                    "length_m": round(sp["smax"] - sp["smin"], 1), **m, "decision": verdict})
    wire = np.flatnonzero(ctx.labels == C.CLS_WIRE)
    back = np.zeros(wire.size, bool)
    to_roof, machine = np.zeros(wire.size, bool), np.zeros(wire.size, bool)
    green, steel = None, []
    if ctx.rgb is not None and any(k for k in crane):
        from sptin_v4.vegetation.veg_engine import is_green
        green = is_green(ctx)
    for sp, is_roof, is_strip in zip(dropped, roof, crane):
        on = _on_span(ctx, sp, wire)
        back |= on
        if is_strip and not is_roof and green is not None and on.any() and green[wire[on]].mean() < C.WIRE_STRIP_MAX_GREEN:
            machine |= on                        # steel high in the air (a crane): not a plant, no class of its own
            pts = index.corridor(sp["o"], sp, C.WIRE_STRIP_BODY_M, 1.0, 1.0)
            _, lat, dz = _side_coords(ctx, sp, pts)
            body = (np.hypot(lat, dz) <= C.WIRE_STRIP_BODY_M) & ~green[pts] & ~ctx.is_ground[pts] \
                & np.isin(ctx.labels[pts], (C.CLS_UNDECIDED, C.CLS_WIRE))
            steel.append(pts[body])
        if is_roof:
            to_roof |= on
    for sp in kept:
        back &= ~_on_span(ctx, sp, wire)
    ctx.labels[wire[back]] = np.where(to_roof[back], C.CLS_BUILDING, np.where(machine[back], C.CLS_UNCLASSIFIED, C.CLS_UNDECIDED))
    if steel:                                    # the last step (building/last_check.py) puts these back to unclassified
        ctx.steel = np.unique(np.concatenate(steel))
        ctx.labels[ctx.steel[ctx.labels[ctx.steel] == C.CLS_UNDECIDED]] = C.CLS_UNCLASSIFIED
    ctx.wire_spans = kept
    ctx.reports["wire_support"] = rep
    ctx.reports["wires"].update(spans=len(kept), points=int((~back).sum()), dropped_spans=len(dropped),
                                length_m=round(float(sum(s["smax"] - s["smin"] for s in kept)), 1))
