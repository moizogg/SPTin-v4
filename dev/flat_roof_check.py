"""Which step loses flat roofs and terraces? One normal run, then every flat, raised, non-green patch that did
not become building is listed with what each step said about it. Changes nothing in the classifier.

    python dev/flat_roof_check.py <file.las|laz> --out <folder> [--pack x0 y0 x1 y1]

--pack (metres from the lower left corner of the file) also writes a ZIP with that part of the cloud and its
SPT result, so a fix can be tried elsewhere. A line is printed every 10 seconds.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "dev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["MPLBACKEND"] = "Agg"
from scipy import ndimage  # noqa: E402

from class_pictures import _render  # noqa: E402
from sptin_v4 import config as C  # noqa: E402

MIN_HAG, MAX_ROUGH, MIN_NZ, MIN_M2 = 2.0, 0.04, 0.95, 3.0
P5 = {0: "looked at, no rule matched", 1: "roof", 2: "on roof", 3: "called branch", 4: "wall", 5: "under roof",
      6: "wall skin", 99: "too far from any accepted roof"}


def pack(path: str, stem: str, box, out: str) -> None:
    import laspy

    from sptin_v4.voters.experts import find_expert_file
    from types import SimpleNamespace
    las = laspy.read(path)
    x, y = np.asarray(las.x), np.asarray(las.y)
    x0, y0 = x.min(), y.min()
    m = np.flatnonzero((x >= x0 + box[0]) & (x < x0 + box[2]) & (y >= y0 + box[1]) & (y < y0 + box[3]))
    small = laspy.LasData(las.header)
    small.points = las.points[m]
    tmp = os.path.join(C.OUT_ROOT, f"{stem}_part.laz")
    small.write(tmp)
    f = find_expert_file(SimpleNamespace(stem=stem, in_path=path, out_dir=""), "dales", None)
    dst = os.path.join(out, f"{stem}_part.zip")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tmp, f"{stem}_part.laz")
        if f:
            q = np.nan_to_num(np.asarray(np.load(f, mmap_mode="r")[m], np.float32))
            npy = tmp.replace(".laz", "_dales_u8.npy")
            np.save(npy, np.round(np.clip(q, 0, 1) * 255).astype(np.uint8))
            z.write(npy, os.path.basename(npy))
    print(f"packed {m.size:,} points{'' if f else ' (no SPT result found!)'}: {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pack", type=float, nargs=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stem = Path(a.las).stem
    if a.pack:
        pack(a.las, stem, a.pack, a.out)

    import sptin_v4.building.building_engine as B
    import sptin_v4.building.edge_refine as E
    import sptin_v4.building.house_parts as H
    import sptin_v4.finalize as F
    import sptin_v4.referee as RF
    import sptin_v4.run_v4 as RV
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.vegetation.veg_engine import is_green
    C.WRITE_DEBUG_PNGS = False
    C.PHASE5["debug"] = True
    state, t0, stop = {"at": "reading"}, time.time(), threading.Event()

    class Last(logging.Handler):
        def emit(self, r):
            state["at"] = r.getMessage()[:80]
    logging.getLogger().addHandler(Last())
    logging.getLogger().setLevel(logging.INFO)

    def beat():
        while not stop.wait(10):
            print(f"   {time.time() - t0:4.0f} s | {state['at']}", flush=True)
    threading.Thread(target=beat, daemon=True).start()

    ctx = read_las(a.las)
    run_ground(ctx)
    snap, keep = {}, {}

    def tap(mod, name, key):
        orig = getattr(mod, name)

        def wrapped(*args, **kw):
            r = orig(*args, **kw)
            snap[key] = (r if name == "assemble" else ctx.labels).copy()
            return r
        setattr(mod, name, wrapped)
    tap(E, "refine_building_points", "roof step")
    tap(RF, "referee_buildings", "referee")
    tap(H, "claim_house_parts", "house parts")
    tap(F, "assemble", "before crown check")
    decide = B.decide_buildings

    def keep_cands(c, d):
        keep["c"] = decide(c, d)
        return keep["c"]
    B.decide_buildings = keep_cands
    cls = RV.run_pipeline(ctx)
    stop.set()
    snap["final"] = cls

    f, g = ctx.feats, ctx.grid
    n_cells = g.shape[0] * g.shape[1]
    green = is_green(ctx)
    up = ~ctx.is_ground & (np.nan_to_num(ctx.hag) >= MIN_HAG)
    flat = up & ~green & (np.nan_to_num(f["rough"], nan=9.0) <= MAX_ROUGH) & (np.abs(np.nan_to_num(f["nz"])) >= MIN_NZ)
    lost = flat & np.isin(cls, (1, 3, 4, 5))
    cnt = np.bincount(ctx.cell[lost], minlength=n_cells)
    allc = np.bincount(ctx.cell[up], minlength=n_cells)
    occ = ((cnt >= 2) & (cnt >= 0.15 * allc)).reshape(g.shape)
    occ = ndimage.binary_opening(occ, structure=np.ones((2, 2), bool))
    comp, n = ndimage.label(occ, structure=np.ones((3, 3), int))
    area = np.bincount(comp.ravel(), minlength=n + 1) * g.res ** 2
    area[0] = 0
    big = [i for i in np.argsort(-area) if area[i] >= MIN_M2]
    pb, pv = ctx.probs.get("dales_building"), ctx.probs.get("dales_veg")
    cand, acc = ctx.rasters["cand_label"].ravel(), ctx.rasters["bldg_accepted"].ravel()
    df = keep["c"]
    idx, code = ctx.p5_debug if hasattr(ctx, "p5_debug") else (np.zeros(0, int), np.zeros(0, int))
    p5 = np.full(ctx.n, 99)
    p5[idx] = code
    pc = comp.ravel()[ctx.cell]
    print(f"\n--- {stem}: {ctx.n:,} points, {ctx.modality}, SPT {ctx.reports['dales_status']}, trust {ctx.reports['spt_tree_trust']}")
    print(f"flat, raised, non-green points: {int(flat.sum()):,}, of these not building: {int(lost.sum()):,}; "
          f"patches >= {MIN_M2:g} m2: {len(big)}, together {sum(area[i] for i in big):.0f} m2")
    marks = []
    for k, i in enumerate(big[:25], 1):
        m = lost & (pc == i)
        cells = np.flatnonzero(comp.ravel() == i)
        cy, cx = np.divmod(cells, g.shape[1])
        X, Y = (cx.mean() + .5) * g.res, (cy.mean() + .5) * g.res
        marks.append((k, X, Y))
        ids, nn = np.unique(cand[cells], return_counts=True)
        what = []
        for c, q in sorted(zip(ids, nn), key=lambda t: -t[1])[:2]:
            sh = q / cells.size
            if c == 0:
                what.append(f"{sh:.0%} never a roof candidate")
            elif acc[cells[cand[cells] == c][0]] > 0:
                what.append(f"{sh:.0%} in accepted roof")
            else:
                r = df.loc[c]
                w = {q_[2:]: float(r[q_]) for q_ in df.columns if q_.startswith("w_") and np.isfinite(r[q_])}
                low = ", ".join(f"{a_} {b_:+.1f}" for a_, b_ in sorted(w.items(), key=lambda t: t[1])[:5])
                what.append(f"{sh:.0%} in refused candidate #{c} ({r['area_m2']:.0f} m2, score {r['total']:+.1f}: {low})")
        track = " > ".join(f"{s} {(v[m] == 6).mean():.0%}" for s, v in snap.items())
        codes, nc = np.unique(p5[m], return_counts=True)
        spt = "" if pb is None else f"SPT building {np.nanmean(pb[m]):.2f} vegetation {np.nanmean(pv[m]):.2f}"
        rgb = "" if ctx.rgb is None else f" | colour {np.median(ctx.rgb[m], axis=0).astype(int).tolist()}"
        print(f"#{k}: {area[i]:.0f} m2 at {X:.0f}, {Y:.0f}, height {np.median(ctx.hag[m]):.1f} m | {spt} | plant score "
              f"{np.nanmedian(f['veg_total'][m]):+.1f}{rgb}\n     {'; '.join(what)}\n     building share: {track}\n"
              f"     roof step: " + ", ".join(f"{P5[int(c)]} {q / m.sum():.0%}" for c, q in zip(codes, nc)), flush=True)

    import matplotlib.pyplot as plt
    x, y = ctx.xyz[:, 0] - g.x0, ctx.xyz[:, 1] - g.y0
    order = np.argsort(ctx.xyz[:, 2], kind="stable")
    box = (0.0, 0.0, float(x.max()) + .01, float(y.max()) + .01)
    px = max(max(box[2:]) / 1400, float(np.sqrt(np.unique((x // 1) * 1e6 + y // 1).size / len(x))))
    img = _render(x, y, order, cls, box, px)
    fig, axs = plt.subplots(1, 2, figsize=(20, 10 * box[3] / box[2] + .5))
    photo = np.full(img.shape, 255, np.uint8)
    if ctx.rgb is not None:
        c8 = np.clip(ctx.rgb.astype(np.float32) / max(np.percentile(ctx.rgb[::50], 99.5), 1) * 255, 0, 255).astype(np.uint8)
        photo[(y[order] / px).astype(int), (x[order] / px).astype(int)] = c8[order]
    for ax, im, ttl in ((axs[0], photo, "photo colours"), (axs[1], img, "classes, numbers = lost flat patches")):
        ax.imshow(im, origin="lower", extent=(0, box[2], 0, box[3]), interpolation="nearest")
        ax.set_title(ttl)
        for k, X, Y in marks:
            ax.text(X, Y, str(k), color="white", fontsize=9, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none"))
    fig.tight_layout()
    dst = os.path.join(a.out, f"{stem}_flat_roofs.png")
    fig.savefig(dst, dpi=110)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
