"""Test the viewer worker the way SPTinVisualizer calls it, from a LAS/LAZ file.

    python -m tools.make_viewer_job <file.las> <job_folder> <pdal_exe> [compare.laz]

Writes <job_folder>/input.bin (SPDALES1: xyz float64, intensity uint16, RGB uint8 when the file has
colour), spt.f16 (the cached SPT probabilities as raw float16 [N,8], if found) and job.json; runs
tools/viewer_worker.py as a separate process (like the viewer), checks the SPDLAB01 envelope, and when a
classified LAZ of the same file is given, reports how many rows got the same class (after 20->66, 64->67).
The staged rows are shuffled on purpose, so a row-order mistake shows up as a low agreement.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


def main():
    import laspy

    src, job_dir, pdal = sys.argv[1], sys.argv[2], sys.argv[3]
    cmp_path = sys.argv[4] if len(sys.argv) > 4 else None
    os.makedirs(job_dir, exist_ok=True)
    las = laspy.read(src)
    n = len(las.points)
    perm = np.random.default_rng(0).permutation(n)          # staged order != file order
    dims = set(las.point_format.dimension_names)
    has_rgb = {"red", "green", "blue"}.issubset(dims)
    fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("i", "<u2")] + \
        ([("r", "u1"), ("g", "u1"), ("b", "u1")] if has_rgb else [])
    rec = np.zeros(n, fields)
    rec["x"], rec["y"], rec["z"] = np.asarray(las.x)[perm], np.asarray(las.y)[perm], np.asarray(las.z)[perm]
    rec["i"] = np.asarray(las.intensity)[perm]
    if has_rgb:
        for ch, nm in (("r", "red"), ("g", "green"), ("b", "blue")):
            v = np.asarray(getattr(las, nm))
            rec[ch] = (v[perm] >> 8 if v.max() > 255 else v[perm]).astype(np.uint8)
    inp = os.path.join(job_dir, "input.bin")
    with open(inp, "wb") as fh:
        fh.write(b"SPDALES1")
        fh.write(np.array([n], "<u8").tobytes())
        fh.write(rec.tobytes())
    del rec
    job = {"input": inp, "output": os.path.join(job_dir, "labels.bin"), "count": n, "pdal": pdal}

    from sptin_v4.io_las import read_las  # noqa: F401  (only to make sure the package imports)
    from sptin_v4 import config as C
    from sptin_v4.voters.experts import find_expert_file
    from types import SimpleNamespace
    stem = os.path.splitext(os.path.basename(src))[0]
    p = find_expert_file(SimpleNamespace(stem=stem, in_path=src, out_dir=job_dir), "dales", None)
    if p:
        probs = np.load(p, mmap_mode="r")
        if probs.shape == (n, 8):
            np.asarray(probs[perm], np.float16).tofile(os.path.join(job_dir, "spt.f16"))
            job["sptProbs"] = os.path.join(job_dir, "spt.f16")
            print("SPT probabilities:", p)
    else:
        print("no cached SPT probabilities: the SPT voter will abstain")
    with open(os.path.join(job_dir, "job.json"), "w") as fh:
        json.dump(job, fh, indent=1)

    t0 = time.time()
    r = subprocess.run([sys.executable, "-s", os.path.join(ROOT, "tools", "viewer_worker.py"),
                        "--job", os.path.join(job_dir, "job.json")])
    print(f"worker exit code {r.returncode} after {time.time() - t0:.0f} s")
    if r.returncode != 0:
        print(open(os.path.join(job_dir, "labels.json")).read())
        sys.exit(1)
    b = open(job["output"], "rb").read()
    ok = len(b) == 16 + n and b[:8] == b"SPDLAB01" and int(np.frombuffer(b[8:16], "<u8")[0]) == n
    print("envelope:", "OK" if ok else "BAD", f"({len(b)} bytes)")
    lab = np.frombuffer(b[16:], np.uint8)
    rep = json.load(open(os.path.join(job_dir, "labels.json")))
    print("classes:", rep["class_counts"], "| voters:", rep["voters"], "| warnings:", rep["warnings"])
    if cmp_path:
        ref = np.asarray(laspy.read(cmp_path).classification, np.uint8)[perm]
        ref = np.where(ref == 20, 66, np.where(ref == 64, 67, ref))
        print(f"same class as {os.path.basename(cmp_path)}: {(lab == ref).mean():.2%} of rows")


if __name__ == "__main__":
    main()
