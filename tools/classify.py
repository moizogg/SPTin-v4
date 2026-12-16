"""Classify one file with a live progress bar + ETA, then report and copy the LAZ to Drive.

    python -m tools.classify /path/in.las [--copy-to /content/drive/MyDrive/sptin_output]

Runs the full pipeline (sptin_v4.run_v4) in a child process and follows its stage log. The bar is
weighted by how long each stage typically takes, so the ETA is meaningful from the first minute.
At the end: what the file is (sensor, density, colour, returns), whether SPT voted, class shares,
wires/towers/poles, stage times, the bit-exact check, and where the LAZ and preview went.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sptin_v4 import config as C  # noqa: E402

# typical share of the run per stage (measured on Ouistreham / cables / Multan)
WEIGHTS = {"read": 4, "ground": 10, "features": 22, "rasters": 4, "voters": 2, "buildings": 18,
           "vegetation_scores": 5, "wires": 5, "fences": 10, "finalize": 10, "write": 2, "verify": 8}
ORDER = list(WEIGHTS)
NAMES = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building",
         14: "wire", 15: "tower", 20: "fence", 64: "pole"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--copy-to", default=os.path.join(C.SPTIN_HOME, "results") if C.SPTIN_HOME else "/content/drive/MyDrive/sptin_output")
    a = ap.parse_args()
    from tqdm import tqdm

    stem = Path(a.las).stem
    out_dir = os.path.join(C.OUT_ROOT, stem)
    log_path = os.path.join(C.OUT_ROOT, f"{stem}_run.log")
    os.makedirs(C.OUT_ROOT, exist_ok=True)
    total = float(sum(WEIGHTS.values()))
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-m", "sptin_v4.run_v4", a.las], cwd=str(ROOT), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    done_w, cur = 0.0, "read"
    tail: list[str] = []
    notes: list[str] = []
    fmt = "{l_bar}{bar}| {n:.0f}% [{elapsed} elapsed, ~{remaining} left] {postfix}"
    with open(log_path, "w") as log, tqdm(total=100, ncols=110, bar_format=fmt) as bar:
        bar.set_postfix_str("reading the file")
        for line in p.stdout:
            log.write(line)
            tail = (tail + [line.rstrip()])[-40:]
            m = re.search(r"\[(\w+)\] \.\.\.", line)
            stage = m.group(1) if m and m.group(1) in WEIGHTS else ("verify" if line.startswith("Verifying") else None)
            if stage and ORDER.index(stage) > ORDER.index(cur):
                done_w = sum(WEIGHTS[s] for s in ORDER[:ORDER.index(stage)])
                cur = stage
                bar.n = 100.0 * done_w / total
                bar.set_postfix_str(stage.replace("_", " "))
                bar.refresh()
            if "abstains" in line or "FAIL" in line or "Error" in line:
                notes.append(line.strip()[:160])
        rc = p.wait()
        if rc == 0:
            bar.n = 100
            bar.set_postfix_str("done")
            bar.refresh()
    secs = time.time() - t0
    summ = os.path.join(out_dir, "run_summary.json")
    if rc != 0 or not os.path.exists(summ):
        print(f"\nFAILED after {secs:.0f} s (exit code {rc}). Last lines of the log ({log_path}):")
        print("\n".join(tail[-15:]))
        sys.exit(1)
    s = json.load(open(summ))
    mr = s.get("modality_raw") or {}
    print(f"\n=== {stem}: done in {secs / 60:.1f} min ===")
    print(f"points {s.get('points'):,} | sensor: {s.get('modality')} | density {float(s.get('density_pts_m2', 0)):.0f} pts/m2"
          f" | grid {s.get('grid_res_m')} m | ground from: {s.get('ground_source')}")
    print(f"SPT (DALES) voted: {'yes' if s.get('dales_ok') else 'NO - ' + str(s.get('dales_status'))}"
          f" | peak memory {s.get('peak_rss_gb')} GB")
    shares = s.get("class_share") or {}
    print("classes: " + "  ".join(f"{NAMES.get(int(c), c)} {100 * float(v):.1f}%" for c, v in shares.items() if float(v) > 0))
    for k in ("wires", "towers", "poles"):
        if s.get(k):
            print(f"{k}: {s[k]}")
    tc = s.get("tower_candidates") or []
    if tc:
        print("tall structures checked for towers (top 25 by height):")
        for r in tc:
            print("   ", r)
    print("has RGB:", (s.get("modality_raw") or {}).get("has_rgb", "?"), "| stage times (s): " + ", ".join(f"{k} {v}" for k, v in (s.get("timings_s") or {}).items()))
    print(f"bit-exact (only the class changed): {'PASS' if s.get('bit_exact') else 'FAIL'}")
    for n in dict.fromkeys(notes):
        print("note:", n)
    out = s.get("output")
    if out and a.copy_to:
        os.makedirs(a.copy_to, exist_ok=True)
        dst = os.path.join(a.copy_to, os.path.basename(out))
        shutil.copy2(out, dst)
        prev = os.path.join(out_dir, "classes_preview.png")
        if os.path.exists(prev):
            shutil.copy2(prev, os.path.join(a.copy_to, f"{stem}_preview.png"))
        print(f"LAZ: {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")
    print(f"preview: {os.path.join(out_dir, 'classes_preview.png')} | full log: {log_path}")


if __name__ == "__main__":
    main()
