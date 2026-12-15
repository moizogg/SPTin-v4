"""Run phases 1-5 once per file and session; later phase tests start from the saved state.

The state after Phase 5 is pickled to OUT_ROOT/<stem>/ctx_p5<tag>.pkl (local Colab disk, not Drive).
It is reused while the input file and the building/ground/feature code are unchanged. config.py is NOT part
of the key (so fence/vegetation settings can change freely): after changing a phase 1-5 setting, use FRESH=1.
"""

import hashlib
import os
import pickle

import numpy as np

CODE_FILES = ["sptin_v4/ground_v4.py", "sptin_v4/features_v4.py", "sptin_v4/rasters.py",
              "sptin_v4/building/candidates.py", "sptin_v4/building/building_engine.py",
              "sptin_v4/building/calibrate.py", "sptin_v4/building/point_geometry.py",
              "sptin_v4/building/edge_refine.py", "sptin_v4/voters/experts.py", "sptin_v4/io_las.py"]


def _key(path, tag):
    h = hashlib.sha1()
    st = os.stat(path)
    h.update(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{tag}".encode())
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in CODE_FILES:
        p = os.path.join(root, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def context_after_phase5(path, tag=""):
    """Returns (ctx, cands) after phases 1-5, from the session cache when possible."""
    from sptin_v4 import config as C
    from sptin_v4.building.edge_refine import refine_building_points
    from sptin_v4.features_v4 import compute_point_features
    from sptin_v4.ground_v4 import run_ground
    from sptin_v4.io_las import read_las
    from sptin_v4.rasters import build_rasters
    from sptin_v4.voters.experts import run_dales, run_flair
    from sptin_v4.voters.map_voter import build_map_rasters
    from tests.test_phase4 import run_from_ctx

    stem = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(C.OUT_ROOT if hasattr(C, "OUT_ROOT") else "/content/sptin_out", stem)
    key = _key(path, tag)
    pk = os.path.join(out_dir, f"ctx_p5{tag}.pkl")
    if os.path.exists(pk) and not os.environ.get("FRESH"):
        with open(pk, "rb") as fh:
            saved_key, ctx, cands = pickle.load(fh)
        if saved_key == key:
            print(f"phases 1-5: loaded from session cache ({os.path.getsize(pk) / 1e9:.1f} GB)")
            return ctx, cands
    ctx = read_las(path)
    run_ground(ctx)
    compute_point_features(ctx)
    build_rasters(ctx)
    build_map_rasters(ctx)
    if tag != "_nodales":
        run_dales(ctx)
    run_flair(ctx)
    cands = run_from_ctx(ctx)
    ctx.labels = np.zeros(ctx.n, np.uint8)
    refine_building_points(ctx)
    try:
        os.makedirs(os.path.dirname(pk), exist_ok=True)
        with open(pk, "wb") as fh:
            pickle.dump((key, ctx, cands), fh, protocol=5)
        print(f"phases 1-5: saved to session cache for reruns ({os.path.getsize(pk) / 1e9:.1f} GB)")
    except (OSError, MemoryError) as e:
        print("phases 1-5: could not save session cache:", e)
    return ctx, cands


def apply_overrides():
    """SPTIN_SET="NAME=value;NAME2=value" overrides config values for one run (values parsed as Python
    literals; dict settings with per-sensor values are set for every sensor)."""
    import ast
    from sptin_v4 import config as C
    spec = os.environ.get("SPTIN_SET", "").strip()
    if not spec:
        return
    for part in spec.split(";"):
        if "=" not in part:
            continue
        k, v = (x.strip() for x in part.split("=", 1))
        val = ast.literal_eval(v)
        old = getattr(C, k)
        if isinstance(old, dict) and not isinstance(val, dict):
            val = {kk: val for kk in old}
        setattr(C, k, val)
        print(f"override {k} = {val}")
