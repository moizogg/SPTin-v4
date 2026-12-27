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

# expected seconds per million points for each stage (measured on 0.4 M - 56 M point clouds; drone data
# spends longer in buildings). Only used for the live progress / ETA; the ETA corrects itself as stages
# finish (actual / expected so far).
RATES = {"airborne_lidar": {"read": 0.4, "ground": 0.6, "features": 0.3, "rasters": 0.3, "voters": 0.2,
                            "buildings": 0.6, "vegetation_scores": 0.45, "wires": 0.35, "fences": 0.7,
                            "finalize": 0.15, "write": 0.2, "verify": 0.4},
         "uav_photogrammetry": {"read": 0.4, "ground": 0.6, "features": 0.6, "rasters": 0.4, "voters": 0.2,
                                "buildings": 3.0, "vegetation_scores": 0.4, "wires": 0.3, "fences": 0.8,
                                "finalize": 0.2, "write": 0.2, "verify": 0.4}}
ORDER = list(RATES["airborne_lidar"])
NAMES = {1: "unclassified", 2: "ground", 3: "low veg", 4: "medium veg", 5: "high veg", 6: "building",
         14: "wire", 15: "tower", 17: "bridge", 20: "fence", 64: "pole"}


def _fmt(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


class _Proc:
    """CPU % and RAM of a process and all its children (Linux /proc)."""

    def __init__(self, pid: int):
        self.pid, self.last = pid, None

    def _pids(self):
        out, todo = [], [self.pid]
        while todo:
            q = todo.pop()
            out.append(q)
            try:
                for t in os.listdir(f"/proc/{q}/task"):
                    with open(f"/proc/{q}/task/{t}/children") as fh:
                        todo += [int(c) for c in fh.read().split()]
            except OSError:
                pass
        return out

    def sample(self):
        ticks, rss = 0, 0
        for q in self._pids():
            try:
                with open(f"/proc/{q}/stat") as fh:
                    f = fh.read().rsplit(")", 1)[1].split()
                ticks += int(f[11]) + int(f[12])
                rss += int(f[21]) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, IndexError, ValueError):
                pass
        now = time.time()
        cpu = None
        if self.last:
            dt = now - self.last[0]
            cpu = 100.0 * (ticks - self.last[1]) / os.sysconf("SC_CLK_TCK") / max(dt, 1e-3)
        self.last = (now, ticks)
        return cpu, rss / 1e9


def run_live(cmd, env, log, label, on_line=None, beat=10.0):
    """Run cmd, echo its important lines at once and a status line every `beat` seconds, whatever the
    child prints. on_line(line) -> optional (stage, message) to show; returns the exit code."""
    import queue
    import threading

    p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    q: "queue.Queue[str | None]" = queue.Queue()

    def reader():
        for ln in p.stdout:
            q.put(ln)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    mon = _Proc(p.pid)
    mon.sample()
    nxt = time.time() + beat
    while True:
        try:
            ln = q.get(timeout=1.0)
        except queue.Empty:
            ln = ""
        if ln is None:
            break
        if ln:
            log.write(ln)
            log.flush()
            if on_line:
                on_line(ln.rstrip())
        if time.time() >= nxt:
            cpu, ram = mon.sample()
            label(cpu, ram)
            nxt = time.time() + beat
    return p.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("las")
    ap.add_argument("--copy-to", default=os.path.join(C.SPTIN_HOME, "results") if C.SPTIN_HOME else "/content/drive/MyDrive/sptin_output")
    ap.add_argument("--spt", action="store_true", help="first compute SPT (DALES) probabilities on the GPU if not cached")
    ap.add_argument("--spt-python", default="/content/spt_env/bin/python")
    ap.add_argument("--beat", type=float, default=10.0, help="seconds between status lines")
    ap.add_argument("--no-check-page", action="store_true", help="used for tiles: the page is made once for the whole cloud")
    ap.add_argument("--spt-only", action="store_true", help="only compute (and cache) the SPT probabilities, then stop")
    a = ap.parse_args()

    stem = Path(a.las).stem
    out_dir = os.path.join(C.OUT_ROOT, stem)
    log_path = os.path.join(C.OUT_ROOT, f"{stem}_run.log")
    os.makedirs(C.OUT_ROOT, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    t0 = time.time()

    # size, sensor guess and memory check up front
    import laspy
    with laspy.open(a.las) as fh:
        npts = int(fh.header.point_count)
        dims = set(fh.header.point_format.dimension_names)

    try:
        avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    except (OSError, IndexError, ValueError):
        avail = float("nan")
    need = 0.3 * npts / 1e6
    print(f"{stem}: {npts:,} points | {os.cpu_count()} CPU cores | RAM free {avail:.0f} GB, expected peak ~{need:.0f} GB")
    if avail == avail and need > 0.9 * avail:
        print("WARNING: this may not fit in memory; use a high-RAM runtime")

    log = open(log_path, "w")

    # ---- optional SPT step (GPU), with per-tile progress
    if a.spt:
        from sptin_v4.voters.experts import find_expert_file
        from types import SimpleNamespace
        have = find_expert_file(SimpleNamespace(stem=stem, in_path=a.las, out_dir=out_dir), "dales", None)
        if have:
            print(f"SPT: cached probabilities found ({have}), skipping")
        elif not os.path.exists(a.spt_python):
            print(f"SPT: no SPT environment at {a.spt_python} - running without SPT")
        else:
            for title, cmd in (("height above ground for SPT", [sys.executable, "-m", "tools.export_hag", a.las]),
                               ("SPT (DALES) on GPU", [a.spt_python, "tools/run_dales.py", a.las])):
                ts = time.time()
                st = {"grid": None, "done": 0, "last": ""}
                print(f"\n>> {title}")

                def on_line(ln, st=st):
                    m = re.search(r"grid (\d+) x (\d+)", ln)
                    if m:
                        st["grid"] = int(m.group(1)) * int(m.group(2))
                    if " core / " in ln:
                        st["done"] += 1
                    if ln.strip() and not ln.startswith(" ") or "FAIL" in ln or "split" in ln or "WARNING" in ln:
                        print(f"   [{_fmt(time.time() - t0)}] {ln.strip()[:150]}", flush=True)
                    st["last"] = ln.strip()[:90]

                def label(cpu, ram, st=st, ts=ts, title=title):
                    tiles = f" | tiles {st['done']}" + (f" of <= {st['grid']}" if st["grid"] else "") if "SPT" in title else ""
                    print(f"   [{_fmt(time.time() - t0)}] {title}: {_fmt(time.time() - ts)} so far{tiles} | "
                          f"CPU {cpu or 0:.0f}% | RAM {ram:.1f} GB | {st['last']}", flush=True)

                rc = run_live(cmd, env, log, label, on_line, a.beat)
                if rc != 0:
                    print(f"   {title} failed (exit {rc}); continuing without SPT")
                    break

    if a.spt_only:
        log.close()
        print(f"SPT step finished in {_fmt(time.time() - t0)}")
        return

    # ---- classification, with a live status line
    modality = {"m": None}
    rates = dict(RATES["airborne_lidar"])
    exp = {k: v * npts / 1e6 + 1.0 for k, v in rates.items()}
    st = {"stage": "read", "since": time.time(), "done": [], "actual": 0.0, "expected": 0.0, "last": ""}
    notes: list[str] = []
    tail: list[str] = []
    print(f"\n>> classification")

    def progress():
        done_exp = sum(exp[s] for s in st["done"])
        total_exp = sum(exp.values())
        cur = exp.get(st["stage"], 1.0)
        el = time.time() - st["since"]
        scale = st["actual"] / st["expected"] if st["expected"] > 0 else 1.0
        frac_cur = min(el / max(cur * scale, 1e-3), 0.95)
        pct = 100.0 * (done_exp + frac_cur * cur) / total_exp
        remain = max(cur * scale - el, 0.0) + scale * sum(exp[s] for s in ORDER
                                                          if s not in st["done"] and s != st["stage"])
        return pct, el, remain

    def on_line(ln):
        tail.append(ln)
        del tail[:-40]
        if "modality=" in ln or "modality " in ln:
            for m_ in RATES:
                if m_ in ln and modality["m"] is None:
                    modality["m"] = m_
                    for k, v in RATES[m_].items():
                        if k not in st["done"]:
                            exp[k] = v * npts / 1e6 + 1.0
        m = re.search(r"\[(\w+)\] \.\.\.", ln)
        stage = m.group(1) if m and m.group(1) in exp else ("verify" if ln.startswith("Verifying") else None)
        if stage and stage != st["stage"] and ORDER.index(stage) > ORDER.index(st["stage"]):
            took = time.time() - st["since"]
            for s_ in ORDER[ORDER.index(st["stage"]):ORDER.index(stage)]:
                st["done"].append(s_)
            st["actual"] += took
            st["expected"] += sum(exp[s_] for s_ in ORDER[ORDER.index(st["stage"]):ORDER.index(stage)])
            print(f"   [{_fmt(time.time() - t0)}] {st['stage'].replace('_', ' ')} done in {_fmt(took)}  ->  {stage.replace('_', ' ')}", flush=True)
            st["stage"], st["since"] = stage, time.time()
        if "abstains" in ln or "FAIL" in ln or "Error" in ln or "Traceback" in ln:
            notes.append(ln.strip()[:160])
            print(f"   [{_fmt(time.time() - t0)}] ! {ln.strip()[:150]}", flush=True)
        msg = re.sub(r"^\S+ \S+ \S+ ", "", ln.strip())
        if msg:
            st["last"] = msg[:80]

    def label(cpu, ram):
        pct, el, remain = progress()
        bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
        print(f"   [{_fmt(time.time() - t0)}] [{bar}] {pct:4.0f}% | {st['stage'].replace('_', ' ')} {_fmt(el)} | "
              f"~{_fmt(remain)} left | CPU {cpu or 0:.0f}% | RAM {ram:.1f} GB | {st['last']}", flush=True)

    rc = run_live([sys.executable, "-m", "sptin_v4.run_v4", a.las], env, log, label, on_line, a.beat)
    log.close()
    if rc == 0:
        print(f"   [{_fmt(time.time() - t0)}] [{'#' * 20}]  100% | done", flush=True)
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
    print(f"building map: {str(s.get('map_n_buildings')) + ' outlines used' if s.get('map_ok') else 'NOT USED, ' + str(s.get('map_status'))}")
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
    if out and not a.no_check_page:
        from tools.check_buildings import make, report
        try:
            made = make({None: os.path.join(out_dir, "doubts.npz")}, out)
            print(report(made))
        except Exception as exc:  # noqa: BLE001
            print(f"check page: could not be made, the result itself is fine: {exc!r}")
    if out and a.copy_to:
        os.makedirs(a.copy_to, exist_ok=True)
        dst = os.path.join(a.copy_to, os.path.basename(out))
        shutil.copy2(out, dst)
        prev = os.path.join(out_dir, "classes_preview.png")
        if os.path.exists(prev):
            shutil.copy2(prev, os.path.join(a.copy_to, f"{stem}_preview.png"))
        for q in ("_check.html", "_check.npz"):
            q = os.path.splitext(out)[0] + q
            if os.path.exists(q):
                shutil.copy2(q, a.copy_to)
        print(f"LAZ: {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")
    print(f"preview: {os.path.join(out_dir, 'classes_preview.png')} | full log: {log_path}")


if __name__ == "__main__":
    main()
