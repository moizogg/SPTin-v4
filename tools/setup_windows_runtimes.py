"""Download and build every Windows runtime the v4 classifier needs (and SPT, as SPTinVisualizer uses it).

Run with any Python 3.8+ on a Windows x64 machine with internet (only the standard library is used):

    python tools\\setup_windows_runtimes.py --out C:\\SPTinRuntimes --spt cpu
    python tools\\setup_windows_runtimes.py --out C:\\SPTinRuntimes --spt cuda --prepare C:\\...\\Tools\\PrepareDALESCpu.py

What it builds in --out:

  ClassifierV4\\Runtime-v1\\   private embeddable CPython 3.11.9 + requirements-windows.txt (no torch, ~200 MB)
  ClassifierV4\\Worker\\       sptin_v4, src, tools from this repository (tools\\viewer_worker.py is the entry)
  SPT\\Runtime-CPU\\ and/or SPT\\Runtime-CUDA\\
                              embeddable CPython 3.11.9 + torch 2.8.0 (+cpu / +cu128) + the same extension
                              versions SPTinVisualizer's DALES runtime uses (torch_scatter 2.1.2,
                              torch_cluster 1.6.3, torch_geometric 2.3.0, pgeof 0.3.4, pycut_pursuit 0.1.4,
                              pygrid_graph 0.0.4, torch_graph_components 0.1.1, torch-ransac3d 2.0.0, ...)
  SPT\\superpoint_transformer\\ SPT source at the commit our runner was written against
  SPT\\spt-2_dales.ckpt        DALES weights (Zenodo 8042712, MD5 checked)
  lock-*.txt                  pip freeze of each runtime

SPT needs FRNN (CUDA-only) for neighbour search; on Windows SPTinVisualizer replaces it with a CPU KD-tree
(its Tools\\PrepareDALESCpu.py + Tools\\DalesCpuNeighbors.py). Pass --prepare <path to PrepareDALESCpu.py>
to apply exactly that patch to the downloaded SPT source; without it the SPT source is left unpatched.

Each step is skipped if already done, so the script can be rerun after a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

PY_VER = "3.11.9"
PY_ZIP = f"https://www.python.org/ftp/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip"
GET_PIP = "https://bootstrap.pypa.io/get-pip.py"
SPT_SHA = "8519525674c1606efdbc98f52ea23aa671f7cbb6"
SPT_ZIP = f"https://github.com/drprojects/superpoint_transformer/archive/{SPT_SHA}.zip"
CKPT_URL = "https://zenodo.org/records/8042712/files/spt-2_dales.ckpt?download=1"
CKPT_MD5 = "c658329e6d1a60a746cef8c62ca94a1d"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# SPT runtime, pinned to what SPTinVisualizer's DALES runtime reports (Python 3.11.9, torch 2.8.0)
SPT_TORCH = {"cpu": ("2.8.0+cpu", "https://download.pytorch.org/whl/cpu", "https://data.pyg.org/whl/torch-2.8.0+cpu.html"),
             "cuda": ("2.8.0+cu128", "https://download.pytorch.org/whl/cu128", "https://data.pyg.org/whl/torch-2.8.0+cu128.html")}
SPT_PINNED = [
    "numpy==1.26.4", "scipy==1.15.3", "pandas==2.3.3", "scikit-learn==1.7.2",
    "laspy==2.7.0", "lazrs==0.9.0", "PyYAML", "tqdm",
    "hydra-core==1.3.2", "omegaconf", "pytorch-lightning==2.6.6", "torchmetrics==0.11.4",
    "torch_geometric==2.3.0", "pgeof==0.3.4", "pycut-pursuit==0.1.4", "pygrid-graph==0.0.4",
    "torch-graph-components==0.1.1", "torch-ransac3d==2.0.0",
]
# other modules SPT's src/ imports at module level (same list as our Linux setup_spt_env.sh)
SPT_EXTRA = ["pyrootutils", "hydra-colorlog", "rich<=14.0", "plyfile", "h5py", "colorhash", "seaborn", "numba",
             "plotly==5.9.0", "psutil", "gitpython", "wandb", "pyproj", "matplotlib", "ipython", "ipywidgets",
             "ipyfilechooser", "six"]


def log(msg: str):
    print(f">> {msg}", flush=True)


def download(url: str, dst: str):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    log(f"downloading {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
            got += len(b)
            if total:
                print(f"\r   {got / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dst)
    return dst


def run(cmd: list[str]):
    print("   $ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"!! failed ({r.returncode}): {' '.join(cmd)}")


def make_python(rt: str, dl: str) -> str:
    """Embeddable CPython 3.11.9 with pip and site-packages enabled. Returns python.exe."""
    exe = os.path.join(rt, "python.exe")
    if os.path.exists(os.path.join(rt, ".pip_ok")):
        return exe
    os.makedirs(rt, exist_ok=True)
    with zipfile.ZipFile(download(PY_ZIP, os.path.join(dl, os.path.basename(PY_ZIP)))) as z:
        z.extractall(rt)
    pth = [f for f in os.listdir(rt) if f.endswith("._pth")][0]
    p = os.path.join(rt, pth)
    lines = [ln.replace("#import site", "import site") for ln in open(p).read().splitlines()]
    if "Lib\\site-packages" not in lines:
        lines.append("Lib\\site-packages")
    open(p, "w").write("\n".join(lines) + "\n")
    gp = download(GET_PIP, os.path.join(dl, "get-pip.py"))
    run([exe, gp, "--no-warn-script-location"])
    open(os.path.join(rt, ".pip_ok"), "w").write("ok")
    return exe


def pip(exe: str, *args: str):
    run([exe, "-m", "pip", "install", "--no-warn-script-location", "--disable-pip-version-check", *args])


def freeze(exe: str, path: str):
    with open(path, "w") as fh:
        subprocess.run([exe, "-m", "pip", "freeze"], stdout=fh, check=True)


def build_classifier(out: str, dl: str):
    base = os.path.join(out, "ClassifierV4")
    rt = os.path.join(base, "Runtime-v1")
    exe = make_python(rt, dl)
    if not os.path.exists(os.path.join(rt, ".deps_ok")):
        log("classifier v4 packages")
        pip(exe, "--only-binary=:all:", "-r", os.path.join(REPO, "requirements-windows.txt"))
        open(os.path.join(rt, ".deps_ok"), "w").write("ok")
    freeze(exe, os.path.join(out, "lock-classifier.txt"))
    wk = os.path.join(base, "Worker")
    log(f"copying worker code to {wk}")
    for d in ("sptin_v4", "src", "tools"):
        dst = os.path.join(wk, d)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(os.path.join(REPO, d), dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    try:
        sha = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
    except OSError:
        sha = ""
    open(os.path.join(base, "VERSION.txt"), "w").write((sha or "unknown") + "\n")
    log("check: importing the worker in the new runtime")
    run([exe, "-s", "-c", "import sys; sys.path[:0]=[r'%s', r'%s\\src', r'%s\\tools']; "
         "import viewer_worker, sptin_v4.run_v4, sptin_v4.ground_v4; print('classifier runtime OK')" % (wk, wk, wk)])


def build_spt(out: str, dl: str, kind: str, prepare: str | None):
    torch_ver, torch_idx, pyg_idx = SPT_TORCH[kind]
    sp = os.path.join(out, "SPT")
    rt = os.path.join(sp, f"Runtime-{kind.upper()}")
    exe = make_python(rt, dl)
    if not os.path.exists(os.path.join(rt, ".deps_ok")):
        log(f"torch {torch_ver} ({'about 3 GB download' if kind == 'cuda' else 'about 200 MB'})")
        pip(exe, f"torch=={torch_ver}", "--index-url", torch_idx)
        log("PyG extensions (torch_scatter 2.1.2, torch_cluster 1.6.3)")
        pip(exe, "--only-binary=:all:", "torch_scatter==2.1.2", "torch_cluster==1.6.3", "-f", pyg_idx)
        log("SPT packages (pinned like SPTinVisualizer)")
        pip(exe, "--prefer-binary", *SPT_PINNED)
        log("modules SPT imports at load time")
        pip(exe, "--prefer-binary", *SPT_EXTRA, "numpy==1.26.4")
        open(os.path.join(rt, ".deps_ok"), "w").write("ok")
    freeze(exe, os.path.join(out, f"lock-spt-{kind}.txt"))

    src = os.path.join(sp, "superpoint_transformer")
    if not os.path.isdir(os.path.join(src, "src")):
        z = download(SPT_ZIP, os.path.join(dl, f"spt-{SPT_SHA[:7]}.zip"))
        log("unpacking SPT source")
        tmp = os.path.join(sp, "_unz")
        with zipfile.ZipFile(z) as zz:
            zz.extractall(tmp)
        os.replace(os.path.join(tmp, os.listdir(tmp)[0]), src)
        os.rmdir(tmp)
        open(os.path.join(src, "SPT_COMMIT.txt"), "w").write(SPT_SHA + "\n")

    ck = os.path.join(sp, "spt-2_dales.ckpt")
    download(CKPT_URL, ck)
    md5 = hashlib.md5(open(ck, "rb").read()).hexdigest()
    if md5 != CKPT_MD5:
        os.remove(ck)
        sys.exit(f"!! checkpoint MD5 {md5} != {CKPT_MD5}; deleted, rerun to download again")
    log(f"checkpoint OK (MD5 {md5})")

    if prepare:
        dst = os.path.join(rt, "upstream")
        if os.path.isdir(dst):
            log(f"SPT already prepared in {dst}")
        else:
            log("applying SPTinVisualizer's CPU patch (PrepareDALESCpu.py)")
            run([exe, "-s", prepare, src, rt])
    else:
        log("no --prepare given: SPT source left unpatched (FRNN neighbour search is CUDA/Linux only)")

    log("check: torch, extensions and SPT packages import")
    run([exe, "-s", "-c",
         "import torch, torch_scatter, torch_cluster, torch_geometric, pgeof, pycut_pursuit, laspy, hydra; "
         "print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available()); "
         "import torch_scatter as ts; x=torch.ones(4); print('scatter_sum', ts.scatter_sum(x, torch.tensor([0,0,1,1])).tolist())"])


def main():
    if os.name != "nt":
        print("note: this builds Windows runtimes; run it on Windows x64")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder to build into")
    ap.add_argument("--spt", choices=["none", "cpu", "cuda", "both"], default="cpu",
                    help="SPT runtime(s) to build (default cpu; cuda needs an NVIDIA GPU + recent driver)")
    ap.add_argument("--prepare", help="path to SPTinVisualizer's Tools\\PrepareDALESCpu.py (CPU patch for SPT)")
    ap.add_argument("--skip-classifier", action="store_true", help="only build SPT")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    dl = os.path.join(out, "_downloads")
    os.makedirs(dl, exist_ok=True)
    if not a.skip_classifier:
        build_classifier(out, dl)
    for kind in ({"none": [], "cpu": ["cpu"], "cuda": ["cuda"], "both": ["cpu", "cuda"]}[a.spt]):
        build_spt(out, dl, kind, a.prepare)
    log(f"done. Downloads cached in {dl} (safe to delete).")
    for f in sorted(os.listdir(out)):
        print("   ", f)


if __name__ == "__main__":
    main()
