#!/bin/bash
# One-time setup of the Superpoint Transformer (SPT) environment on Colab (GPU runtime).
# Mirrors the official install.sh (torch 2.2.0, PyG wheels, FRNN), but with micromamba,
# Python 3.10 and CUDA 12.1 wheels, and without Jupyter/visualisation extras.
#
# After the first successful run it saves a snapshot to Drive; later sessions restore
# that snapshot in ~2-3 minutes instead of reinstalling.
set -euo pipefail
export MPLBACKEND=Agg      # Colab sets a notebook-only backend the SPT env does not have

# On Colab everything lives in /content (+ Drive cache). Elsewhere set SPTIN_HOME to one folder.
BASE=${SPTIN_HOME:-/content}
ENV=$BASE/spt_env
SPT=$BASE/superpoint_transformer
SPT_COMMIT=8519525                       # the commit our runner was written against
if [ -n "${SPTIN_HOME:-}" ]; then CACHE=$SPTIN_HOME/cache; else CACHE=/content/drive/MyDrive/sptin_cache; fi
SNAP=$CACHE/spt_env_snapshot.tar.gz
CKPT=$CACHE/models/spt-2_dales.ckpt
MM=$BASE/bin/micromamba

mkdir -p "$CACHE/models" "$CACHE/experts" "$BASE/bin"

# --- DALES weights (2.9 MB, official Zenodo record 8042712) -------------------------
if [ ! -s "$CKPT" ]; then
  echo ">> downloading spt-2_dales.ckpt"
  curl -sL -o "$CKPT" "https://zenodo.org/records/8042712/files/spt-2_dales.ckpt?download=1"
fi
ls -la "$CKPT"

DONE=$ENV/.sptin_setup_complete

# --- fast path: already done, or restore snapshot ------------------------------------
if [ -f "$DONE" ]; then
  echo ">> SPT env already present"; exit 0
fi
if [ -s "$SNAP" ]; then
  echo ">> restoring SPT env snapshot from Drive"
  tar -xzf "$SNAP" -C "$BASE"
  "$ENV/bin/python" -c "import torch, src" 2>/dev/null || true
  echo ">> restored"; exit 0
fi

# --- full install (each step is skipped if it already succeeded) ---------------------
PIP="$ENV/bin/python -m pip install -q"
if [ -x "$ENV/bin/python" ] && "$ENV/bin/python" -c "import torch, torch_geometric, torch_scatter, pgeof, pycut_pursuit, laspy" 2>/dev/null; then
  touch "$ENV/.step_python_deps"; echo ">> python deps already installed"
fi
if [ ! -f "$ENV/.step_python_deps" ]; then
[ -x "$MM" ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$BASE" bin/micromamba
"$MM" create -y -q -p "$ENV" -c conda-forge python=3.10 pip git

echo ">> torch 2.2.0 (cu121)"
$PIP torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
echo ">> PyG extensions"
$PIP pyg_lib torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
echo ">> python deps"
$PIP "numpy<2" torch_geometric==2.3.0 torchmetrics==0.11.4 pytorch-lightning pyrootutils \
     hydra-core hydra-colorlog "rich<=14.0" plyfile h5py colorhash seaborn numba plotly==5.9.0 \
     scikit-learn pandas psutil gitpython wandb torch-ransac3d pgeof pycut-pursuit pygrid-graph \
     torch-graph-components "laspy[lazrs]" pyproj matplotlib
touch "$ENV/.step_python_deps"
fi

# packages SPT imports at module level that are not in install.sh's core list (checked against
# every top-level import in SPT's src/); open3d and torchsparse are only imported lazily, not needed
if ! "$ENV/bin/python" -c "import IPython, ipywidgets, ipyfilechooser, six, tqdm, colorhash, plotly, seaborn, numba, git, wandb, psutil" 2>/dev/null; then
  echo ">> notebook/utility packages SPT imports"
  $PIP ipython ipywidgets ipyfilechooser six tqdm colorhash plotly==5.9.0 seaborn numba gitpython wandb psutil "numpy<2"
fi

echo ">> superpoint_transformer @ $SPT_COMMIT"
if [ ! -d "$SPT/src" ]; then
  git clone -q https://github.com/drprojects/superpoint_transformer.git "$SPT"
  git -C "$SPT" checkout -q "$SPT_COMMIT"
fi

echo ">> FRNN (CUDA build, a few minutes; log: $BASE/frnn_build.log)"
# torch 2.2 is built for CUDA 12.1; Colab's system CUDA may be newer (13.x) and its gcc too new
# for CUDA 12.1. So we compile with a CUDA 12.1 nvcc + gcc 11 installed inside our own env.
if [ ! -f "$ENV/.step_cuda121" ]; then
  [ -x "$MM" ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$BASE" bin/micromamba
  echo "   installing CUDA 12.1 compiler + gcc 11 into the env"
  "$MM" install -y -q -p "$ENV" -c nvidia/label/cuda-12.1.1 -c conda-forge \
      cuda-nvcc cuda-cudart-dev cuda-cccl "gxx_linux-64=11" "gcc_linux-64=11"
  [ -e "$ENV/lib64" ] || ln -s "$ENV/lib" "$ENV/lib64"
  touch "$ENV/.step_cuda121"
fi
export CUDA_HOME=$ENV
export PATH=$ENV/bin:$PATH
export CC=$ENV/bin/x86_64-conda-linux-gnu-gcc
export CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
# CUDA library headers torch includes (cusparse.h, cublas_v2.h, cusolverDn.h, ...) ship inside
# the nvidia-*-cu12 pip wheels that torch already installed: add all their include folders.
NV_INC=$(ls -d "$ENV"/lib/python3.10/site-packages/nvidia/*/include 2>/dev/null | tr '\n' ':')
export CPATH=${NV_INC}$ENV/include:$ENV/targets/x86_64-linux/include${CPATH:+:$CPATH}
for h in cusparse.h cublas_v2.h cusolverDn.h; do
  if ! ls "$ENV"/lib/python3.10/site-packages/nvidia/*/include/$h >/dev/null 2>&1; then
    echo "   $h not in pip wheels, installing CUDA 12.1 dev headers"
    "$MM" install -y -q -p "$ENV" -c nvidia/label/cuda-12.1.1 libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev
    break
  fi
done
export LIBRARY_PATH=$ENV/lib:$ENV/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export TORCH_CUDA_ARCH_LIST="${SPTIN_CUDA_ARCH:-6.1;7.0;7.5;8.0;8.6;8.9}"   # GTX 10xx, V100, T4/RTX 20xx, A100, RTX 30xx/A10, RTX 40xx/L4
"$ENV/bin/python" -m pip install -q "setuptools<70" wheel ninja   # FRNN setup.py needs pkg_resources
echo "   nvcc: $("$ENV/bin/nvcc" --version | grep release)"
echo "   gcc:  $($CC --version | head -1)"
[ -d "$SPT/src/dependencies/FRNN" ] || git clone -q --recursive https://github.com/lxxue/FRNN.git "$SPT/src/dependencies/FRNN"
build() {   # $1 = folder; shows the real compiler error if it fails
  if ! (cd "$1" && "$ENV/bin/python" -m pip install -v --no-build-isolation . >> $BASE/frnn_build.log 2>&1); then
    echo "!! build failed in $1 -- last lines of the log:"
    grep -iE "error|fatal|unsupported|mismatch" $BASE/frnn_build.log | tail -25
    tail -15 $BASE/frnn_build.log
    exit 1
  fi
}
: > $BASE/frnn_build.log
"$ENV/bin/python" -c "import prefix_sum" 2>/dev/null && echo "   prefix_sum already built" || build "$SPT/src/dependencies/FRNN/external/prefix_sum"
"$ENV/bin/python" -c "import frnn" 2>/dev/null && echo "   FRNN already built" || build "$SPT/src/dependencies/FRNN"

echo ">> import check"
(cd "$SPT" && "$ENV/bin/python" -c "
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
import src, src.data, src.utils, src.transforms, src.models, src.nn
from src.utils import init_config; from src.transforms import instantiate_datamodule_transforms
cfg = init_config(overrides=['experiment=semantic/dales']); print('SPT config OK')
from src.dependencies.FRNN import frnn; print('FRNN OK')")

touch "$DONE"
if [ -z "${SPTIN_HOME:-}" ]; then
  echo ">> saving snapshot to Drive (next sessions restore it in ~2-3 min)"
  tar -czf "$SNAP" -C /content spt_env superpoint_transformer
  ls -la "$SNAP"
elif [ "${SPTIN_SLIM:-0}" = "1" ]; then
  # FRNN is built: the compiler (nvcc + gcc, a few GB) is no longer needed; the CUDA runtime stays
  echo ">> SPTIN_SLIM=1: removing nvcc + gcc used only for the FRNN build"
  "$MM" remove -y -q -p "$ENV" cuda-nvcc gxx_linux-64 gcc_linux-64 >/dev/null 2>&1 || true
  "$MM" clean -a -y >/dev/null 2>&1 || true
  "$ENV/bin/python" -m pip cache purge >/dev/null 2>&1 || true
  if (cd "$SPT" && "$ENV/bin/python" -c "from src.dependencies.FRNN import frnn" 2>/dev/null); then
    echo "   FRNN still imports: OK"
  else
    echo "!! FRNN no longer imports: rerun this script without SPTIN_SLIM to rebuild it"
    rm -f "$DONE"
  fi
fi
echo ">> done"
