"""SPTinVisualizer (Windows viewer) worker for the v4 classifier.

Same envelope as the existing DALES worker:

    python -s tools/viewer_worker.py --job job.json

job.json keys
    input        path to the staged points: ASCII "SPDALES1", uint64 count, then per row
                 3 x float64 XYZ (metres), uint16 intensity, optional 3 x uint8 RGB
                 ("inputWindows" is accepted as an alias)
    output       path of the result: ASCII "SPDLAB01", uint64 count, one uint8 class per staged row
    count        expected row count (checked)
    pdal         absolute path of pdal.exe (ground via the PDAL command line); required
    sptProbs     optional: raw little-endian float16 [N, 8] SPT (DALES) probabilities in staged order;
                 missing or unreadable -> the SPT voter abstains and the run goes on
    sensor       optional: "auto" (default), "airborne_lidar" or "uav_photogrammetry"
    classMap     optional: {"20": 66, "64": 67} style overrides (v4 code -> viewer code)
    allowOnlineMaps  optional, default false: the classifier never goes online unless this is true

Output rows are always in staged order. Progress is printed as "<stage> NN%" lines (flushed).
Scratch files go into the output's folder; the result is written to a temporary name and renamed when
complete. Exit code 0 = success, 1 = failure (message on stderr and in the JSON report when possible).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# v4 class -> viewer class (viewer: 64 car, 65 truck, 66 fence, 67 pole, 68 unsupported vegetation)
DEFAULT_CLASS_MAP = {20: 66, 64: 67}
VIEWER_OK = set(range(0, 23)) | set(range(64, 69))

# share of the run each stage takes (measured on 8 M - 56 M point clouds), for an even progress bar
STAGE_WEIGHTS = {"read": 2, "ground": 15, "features": 6, "rasters": 6, "voters": 6, "buildings": 9,
                 "vegetation_scores": 10, "wires": 8, "fences": 22, "finalize": 5, "write": 1}


class Progress:
    def __init__(self):
        self.total = float(sum(STAGE_WEIGHTS.values()))
        self.done = 0.0
        self.last = -1

    def emit(self, stage: str, pct: float | None = None):
        p = int(pct if pct is not None else 100.0 * self.done / self.total)
        p = max(self.last, min(p, 100))
        self.last = p
        print(f"{stage.replace('_', ' ').capitalize()} {p}%", flush=True)

    def hook(self, stage: str, what: str):
        if what == "start":
            self.emit(stage)
        else:
            self.done += STAGE_WEIGHTS.get(stage, 0)
            self.emit(stage)


def read_staged(path: str, count: int | None):
    """SPDALES1 -> xyz (N,3) float64, intensity (N,) uint16, rgb (N,3) uint8 or None. Memory-mapped."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        magic = fh.read(8)
        n = int(np.frombuffer(fh.read(8), "<u8")[0])
    if magic != b"SPDALES1":
        raise ValueError(f"not an SPDALES1 file (magic {magic!r})")
    if count is not None and int(count) != n:
        raise ValueError(f"count mismatch: job says {count}, file says {n}")
    if n == 0:
        raise ValueError("no rows")
    rec = (size - 16) / n
    if rec == 26:
        dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("i", "<u2")])
    elif rec == 29:
        dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("i", "<u2"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    else:
        raise ValueError(f"unexpected record size {rec} bytes (file {size} bytes, {n} rows)")
    a = np.memmap(path, dtype=dt, mode="r", offset=16, shape=(n,))
    xyz = np.empty((n, 3), np.float64)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = a["x"], a["y"], a["z"]
    inten = np.asarray(a["i"]).copy()
    rgb = np.c_[a["r"], a["g"], a["b"]].astype(np.uint8) if rec == 29 else None
    del a
    return xyz, inten, rgb


def write_labels(path: str, cls: np.ndarray):
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(b"SPDLAB01")
        fh.write(np.array([cls.size], "<u8").tobytes())
        fh.write(np.ascontiguousarray(cls, np.uint8).tobytes())
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_report(path: str, rep: dict):
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, default=str)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    with open(args.job, encoding="utf-8-sig") as fh:
        job = json.load(fh)
    out = job["output"]
    job_dir = os.path.dirname(os.path.abspath(out))
    report_path = os.path.join(job_dir, "labels.json")
    rep: dict = {"worker": "sptin_v4", "status": "failed", "warnings": []}
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(os.path.join(job_dir, "worker.log"), encoding="utf-8")])
    try:
        # configure before the classifier modules read their settings
        os.environ["SPTIN_HOME"] = job_dir
        os.environ["SPTIN_SCRATCH"] = os.path.join(job_dir, "scratch")
        pdal = job.get("pdal") or ""
        if not pdal or not os.path.isfile(pdal):
            raise FileNotFoundError(f"pdal executable not found: {pdal!r}")
        os.environ["SPTIN_PDAL_EXE"] = pdal
        from sptin_v4 import config as C
        C.PDAL_EXE, C.SCRATCH_DIR = pdal, os.environ["SPTIN_SCRATCH"]
        C.GROUND_CACHE_DIR = ""
        C.WRITE_DEBUG_PNGS = False
        C.EXPERT_CACHE_DIRS = ()
        spt = job.get("sptProbs")
        C.DALES_PROBS_PATH = spt if spt else os.path.join(job_dir, "__no_spt__.f16")
        C.FLAIR_PROBS_PATH = os.path.join(job_dir, "__no_flair__.npy")
        C.SAM3_ENABLED = False
        # fully offline by default: the public building-outline voter (internet download) is off unless
        # the job explicitly allows it
        C.MAP_ENABLED = bool(job.get("allowOnlineMaps", False))

        import sptin_v4.run_v4 as R
        from sptin_v4.ground_v4 import run_ground
        from sptin_v4.io_las import ctx_from_arrays

        prog = Progress()
        R.PROGRESS_HOOK = prog.hook
        prog.emit("Reading points")
        xyz, inten, rgb = read_staged(job.get("input") or job["inputWindows"], job.get("count"))
        ctx = ctx_from_arrays(xyz, "job", os.path.join(job_dir, "v4"), intensity=inten, rgb=rgb,
                              sensor=job.get("sensor", "auto"))
        prog.done += STAGE_WEIGHTS["read"]
        with R._Timer(ctx, "ground"):
            run_ground(ctx)
        cls = R.run_pipeline(ctx)

        cmap = dict(DEFAULT_CLASS_MAP)
        cmap.update({int(k): int(v) for k, v in (job.get("classMap") or {}).items()})
        lut = np.arange(256, dtype=np.uint8)
        for k, v in cmap.items():
            lut[k] = v
        out_cls = lut[np.asarray(cls, np.uint8)]
        bad = sorted(set(np.unique(out_cls).tolist()) - VIEWER_OK)
        if bad:
            rep["warnings"].append(f"classes outside the viewer table: {bad}")
        with R._Timer(ctx, "write"):
            write_labels(out, out_cls)

        u, c = np.unique(out_cls, return_counts=True)
        for k in ("dales_status", "flair_status", "map_status"):
            if isinstance(ctx.reports.get(k), str) and not ctx.reports[k].startswith("ok"):
                rep["warnings"].append(f"{k}: {ctx.reports[k]}")
        rep.update({
            "status": "ok", "rows": int(ctx.n), "elapsed_s": round(time.time() - t0, 1),
            "class_counts": {int(a): int(b) for a, b in zip(u, c)}, "class_map": cmap,
            "sensor": ctx.modality, "density_pts_m2": ctx.reports.get("density_pts_m2"),
            "voters": {"spt_dales": bool(ctx.reports.get("dales_ok")), "flair": bool(ctx.reports.get("flair_ok")),
                       "map": bool(ctx.reports.get("map_ok"))},
            "stage_s": ctx.timings, "wires": ctx.reports.get("wires"), "towers": ctx.reports.get("towers"),
            "poles": ctx.reports.get("poles"),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "platform": platform.platform()},
        })
        try:
            import subprocess
            rep["versions"]["classifier"] = subprocess.run(
                ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                timeout=5).stdout.strip() or None
        except Exception:  # noqa: BLE001
            pass
        write_report(report_path, rep)
        prog.emit("Done", 100)
        return 0
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        print(msg, file=sys.stderr, flush=True)
        logging.getLogger(__name__).error("%s\n%s", msg, traceback.format_exc())
        rep.update({"error": msg, "elapsed_s": round(time.time() - t0, 1)})
        try:
            write_report(report_path, rep)
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
