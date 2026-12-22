"""Standalone experiment: is a fitted wire really hanging, or is it a line on a surface (ridge, eave)?

Changes nothing in the classifier. ``install()`` wraps ``detect_wires`` at run time, so towers, poles and
all later stages see only the spans that passed; without it the pipeline runs exactly as before.

Why: with no laser echoes nothing is recorded under a roof, so its points pass the open-air test, and a
line on any plane scores ~3.3 on the isolation test (shell 2.0 m wide / core 0.6 m wide), below the limit of 5.

Test: beside the line, on either side, 0.3 m steps out to 1.5 m are checked in every piece of its length
(1 m, longer in sparse clouds), on ALL points whatever their label. A piece counts as attached when the
steps are filled, continuous in height, and hide what is under them: parallel wires close together also
fill the steps, but the ground shows through them. A span attached along >= ATTACH_MAX of its length is
not a wire. Too few points = no evidence = the span is kept.

Second rule, for roof edges and facade tops (Swiss drone data): dense wall points right under the edge make
it look open to the first rule. Such a span is dropped when three independent signs agree: what lies beside
it is mostly building, its own points are not line-like, and SPT does not see wire / pole there. ``seen_below`` (share of the length with points well below the line) is report only:
over water a real wire has nothing below it either.

    python dev/wire_support_check.py <file.las|laz>     # full pipeline with the check, prints every span
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sptin_v4 import config as C  # noqa: E402
import sptin_v4.wires.wire_engine as W  # noqa: E402

STEP_M = 0.3
N_STEPS = 4            # 0.3-0.6, 0.6-0.9, 0.9-1.2, 1.2-1.5 m from the line
MAX_JUMP_M = 0.9       # height change between neighbouring steps (a 60 degree roof changes 0.52 m on average)
PIECE_MIN_PTS = 4      # a piece is long enough to expect this many points per step ...
PIECE_MAX_M = 5.0      # ... between 1 m and this
ATTACH_MAX = 0.5
EDGE_MIN_BUILDING = 0.5     # second rule: share of building among the decided points beside the line ...
EDGE_MAX_LINEARITY = 0.5    # ... median linearity of the points on the line (the 5 Swiss roof edges: 0.34-0.43) ...
EDGE_MAX_SPT = 0.2          # ... SPT wire / pole on the line (the same 5: 0.00-0.15); without SPT the other two decide
BELOW_M = 1.5
BELOW_HALF_W_M = 0.75
SEEN_MIN_SHARE = 0.05  # a surface is open when more than this share of a step's points lies under it (fewer = stray points)


def _side_coords(ctx, sp, pts):
    P = ctx.xyz[pts] - sp["o"]
    d = P[:, :2] - sp["c"]
    s = d @ sp["u"]
    lat = d @ np.array([-sp["u"][1], sp["u"][0]])
    a2, a1, a0 = sp["poly"]
    return s, lat, P[:, 2] - (a2 * s * s + a1 * s + a0)


def measure(ctx, sp, index) -> dict:
    """``attached`` (best side) and ``seen_below``, both as shares of the span's pieces."""
    pts = index.corridor(sp["o"], sp, STEP_M * (N_STEPS + 1) + 0.5, 0.0, 0.0)
    s, lat, dz = _side_coords(ctx, sp, pts)
    length = sp["smax"] - sp["smin"]
    half = STEP_M * (N_STEPS + 1)
    dens = ((np.abs(lat) <= half) & (s >= sp["smin"]) & (s <= sp["smax"])).sum() / (2 * half * length)
    piece = float(np.clip(PIECE_MIN_PTS / max(dens * STEP_M, 1e-6), 1.0, PIECE_MAX_M))
    nb = max(1, int(np.ceil(length / piece)))
    b = np.floor((s - sp["smin"]) / piece).astype(int)
    ok = (b >= 0) & (b < nb)
    pts, s, lat, dz, b = pts[ok], s[ok], lat[ok], dz[ok], b[ok]
    below = np.unique(b[(np.abs(lat) <= BELOW_HALF_W_M) & (dz <= -BELOW_M)]).size / nb
    best = 0.0
    for side in (1, -1):
        k = np.floor(lat * side / STEP_M).astype(int) - 1
        good = np.ones(nb, bool)
        prev = np.zeros(nb)                      # the line itself
        for j in range(N_STEPS):
            # surface height in this step: the point closest in height to the previous step
            m = k == j
            gap = np.abs(dz[m] - prev[b[m]])
            o = np.lexsort((gap, b[m]))
            bb, first = np.unique(b[m][o], return_index=True)
            hit = np.zeros(nb, bool)
            hit[bb] = gap[o][first] <= MAX_JUMP_M
            nxt = prev.copy()
            nxt[bb] = dz[m][o][first]
            good &= hit
            if j >= 1:                           # something seen under this step: not a closed surface
                under = np.bincount(b[m][dz[m] < nxt[b[m]] - BELOW_M], minlength=nb)
                good &= under <= SEEN_MIN_SHARE * np.bincount(b[m], minlength=nb)
            prev = nxt
        best = max(best, float(good.mean()))
    # what the surface beside the line is labelled already (undecided / wire points have no say)
    lab = ctx.labels[pts[(np.abs(lat) > STEP_M) & (np.abs(dz) <= BELOW_M)]]
    lab = lab[(lab != C.CLS_UNDECIDED) & (lab != C.CLS_WIRE)]
    on = pts[(np.abs(lat) <= STEP_M) & (np.abs(dz) <= STEP_M)]
    n_bld = int((lab == C.CLS_BUILDING).sum())
    # a handful of building points beside a long line says nothing
    beside = n_bld / lab.size if n_bld >= max(10, 0.1 * on.size) else 0.0
    st = ctx.probs.get("dales_struct") if ctx.probs else None
    lin = float(np.median(np.nan_to_num(ctx.feats["linearity"][on]))) if on.size else 1.0
    spt = float(np.mean(np.nan_to_num(np.asarray(st[on], np.float32)))) if st is not None and on.size else None
    return {"attached": round(best, 2), "seen_below": round(below, 2), "building_beside": round(beside, 2),
            "linearity": round(lin, 2), "spt_wire": None if spt is None else round(spt, 2)}


def decide(m: dict) -> str:
    if m["attached"] >= ATTACH_MAX:
        return "surface"
    if (m["building_beside"] >= EDGE_MIN_BUILDING and m["linearity"] < EDGE_MAX_LINEARITY
            and (m["spt_wire"] is None or m["spt_wire"] < EDGE_MAX_SPT)):
        return "roof edge"
    return "wire"


def profile(ctx, sp, index, half: float = 2.4) -> list[str]:
    """Cross-section of a span as text: per 0.3 m step sideways, what lies there (for judging by eye)."""
    pts = index.corridor(sp["o"], sp, half + 0.5, 0.0, 0.0)
    s, lat, dz = _side_coords(ctx, sp, pts)
    ok = (s >= sp["smin"]) & (s <= sp["smax"]) & (np.abs(lat) < half)
    pts, s, lat, dz = pts[ok], s[ok], lat[ok], dz[ok]
    nb = max(1, int(np.ceil(sp["smax"] - sp["smin"])))
    piece = np.minimum((s - sp["smin"]).astype(int), nb - 1)
    st = ctx.probs.get("dales_struct") if ctx.probs else None
    on = (np.abs(lat) <= STEP_M) & (np.abs(dz) <= STEP_M)
    hag = np.nan_to_num(ctx.hag[pts[on]]) if on.any() else np.zeros(1)
    out = [f"height above ground {np.median(hag):.1f} m | on the line: {int(on.sum())} points, linearity "
           f"{np.nanmedian(np.nan_to_num(ctx.feats['linearity'][pts[on]])) if on.any() else 0:.2f}, SPT wire/pole "
           + (f"{np.nanmean(np.asarray(st, np.float32)[pts[on]]):.2f}" if st is not None and on.any() else "-"),
           "  side m | points | near line height: filled, height | under it >1.5 m: share, of length | building share"]
    k = np.floor(lat / STEP_M + 0.5).astype(int)
    for j in range(int(k.min(initial=0)), int(k.max(initial=0)) + 1):
        m = k == j
        if not m.any():
            continue
        near, under = m & (np.abs(dz) <= BELOW_M), m & (dz < -BELOW_M)
        out.append(f"  {j * STEP_M:+5.1f}  | {int(m.sum()):>6} | {np.unique(piece[near]).size / nb:5.2f}, "
                   f"{np.median(dz[near]) if near.any() else float('nan'):+5.2f} m | {under.sum() / m.sum():5.2f}, "
                   f"{np.unique(piece[under]).size / nb:4.2f} | {(ctx.labels[pts[m]] == C.CLS_BUILDING).mean():4.2f}")
    return out


def _on_span(ctx, sp, pts, slack: float = 0.02) -> np.ndarray:
    s, lat, dz = _side_coords(ctx, sp, pts)
    lo = sp["smin"] - max(sp["walk"][0], C.WIRE_EXTEND_M) - 0.1
    hi = sp["smax"] + max(sp["walk"][1], C.WIRE_EXTEND_M) + 0.1
    r = C.WIRE_RECRUIT_M + slack
    return (np.abs(lat) <= r) & (np.abs(dz) <= r) & (s >= lo) & (s <= hi)


def check_spans(ctx) -> None:
    """After detect_wires: drop attached spans, their points become building when the surface
    beside them is mostly building, otherwise undecided again (later stages decide)."""
    spans = getattr(ctx, "wire_spans", None) or []
    if not spans:
        return
    index = W._CellIndex(ctx, np.ones(ctx.n, bool))
    kept, dropped, roof, rep, around = [], [], [], [], []
    for sp in spans:
        m = measure(ctx, sp, index)
        verdict = decide(m)
        out = verdict != "wire"
        (dropped if out else kept).append(sp)
        if out:
            roof.append(m["building_beside"] >= 0.5)
        mid = sp["o"][:2] + sp["c"] + sp["u"] * (sp["smin"] + sp["smax"]) / 2
        rep.append({"x": round(float(mid[0]), 1), "y": round(float(mid[1]), 1),
                    "length_m": round(sp["smax"] - sp["smin"], 1), **m, "decision": verdict,
                    "profile": profile(ctx, sp, index)})
        around.append(index.corridor(sp["o"], sp, 4.0, 4.0, 4.0))
    wire = np.flatnonzero(ctx.labels == C.CLS_WIRE)
    back = np.zeros(wire.size, bool)
    to_roof = np.zeros(wire.size, bool)
    for sp, is_roof in zip(dropped, roof):
        on = _on_span(ctx, sp, wire)
        back |= on
        if is_roof:
            to_roof |= on
    for sp in kept:
        back &= ~_on_span(ctx, sp, wire)
    ctx.labels[wire[back]] = np.where(to_roof[back], C.CLS_BUILDING, C.CLS_UNDECIDED)
    ctx.wire_spans = kept
    ctx.reports["wire_support"] = rep
    ctx.wire_around = np.unique(np.concatenate(around))     # every point within ~4 m of a span
    ctx.reports["wires"].update(spans=len(kept), points=int((~back).sum()), dropped_spans=len(dropped))


def install() -> None:
    orig = W.detect_wires
    if getattr(orig, "_with_support", False):
        return

    def detect_wires(ctx):
        orig(ctx)
        check_spans(ctx)
    detect_wires._with_support = True
    W.detect_wires = detect_wires


if __name__ == "__main__":
    import logging

    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.run_v4 import run_pipeline
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    install()
    for path in sys.argv[1:]:
        ctx_ = read_las(path)
        run_ground(ctx_)
        run_pipeline(ctx_)
        print(path)
        for r_ in ctx_.reports.get("wire_support", []):
            print("  ", r_)
        print("  ", {k_: ctx_.reports.get(k_) for k_ in ("wires", "towers", "class_share")})
