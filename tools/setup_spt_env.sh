#!/bin/bash
# One-time setup of the Superpoint Transformer (SPT) environment on Colab (GPU runtime).
# Mirrors the official install.sh (torch 2.2.0, PyG wheels, FRNN), but with micromamba,
# Python 3.10 and CUDA 12.1 wheels, and without Jupyter/visualisation extras.
#
# After the first successful run it saves a snapshot to Drive; later sessions restore
# that snapshot in ~2-3 minutes instead of reinstalling.
set -euo pipefail

ENV=/content/spt_env
SPT=/content/superpoint_transformer
SPT_COMMIT=8519525                       # the commit our runner was written against
CACHE=/content/drive/MyDrive/sptin_cache
SNAP=$CACHE/spt_env_snapshot.tar.gz
CKPT=$CACHE/models/spt-2_dales.ckpt
MM=/content/bin/micromamba

mkdir -p "$CACHE/models" "$CACHE/experts" /content/bin

# --- DALES weights (2.9 MB, official Zenodo record 8042712) -------------------------
if [ ! -s "$CKPT" ]; then
  echo ">> downloading spt-2_dales.ckpt"
  curl -sL -o "$CKPT" "https://zenodo.org/records/8042712/files/spt-2_dales.ckpt?download=1"
fi
ls -la "$CKPT"

# --- fast path: restore snapshot -----------------------------------------------------
if [ -x "$ENV/bin/python" ] && [ -d "$SPT/src" ]; then
  echo ">> SPT env already present"; exit 0
fi
if [ -s "$SNAP" ]; then
  echo ">> restoring SPT env snapshot from Drive"
  tar -xzf "$SNAP" -C /content
  "$ENV/bin/python" -c "import torch, src" 2>/dev/null || true
  echo ">> restored"; exit 0
fi

# --- full install --------------------------------------------------------------------
[ -x "$MM" ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba
"$MM" create -y -q -p "$ENV" -c conda-forge python=3.10 pip git
PIP="$ENV/bin/python -m pip install -q"

echo ">> torch 2.2.0 (cu121)"
$PIP torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
echo ">> PyG extensions"
$PIP pyg_lib torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
echo ">> python deps"
$PIP "numpy<2" torch_geometric==2.3.0 torchmetrics==0.11.4 pytorch-lightning pyrootutils \
     hydra-core hydra-colorlog "rich<=14.0" plyfile h5py colorhash seaborn numba plotly==5.9.0 \
     scikit-learn pandas psutil gitpython wandb torch-ransac3d pgeof pycut-pursuit pygrid-graph \
     torch-graph-components "laspy[lazrs]" pyproj matplotlib

echo ">> superpoint_transformer @ $SPT_COMMIT"
rm -rf "$SPT"
git clone -q https://github.com/drprojects/superpoint_transformer.git "$SPT"
git -C "$SPT" checkout -q "$SPT_COMMIT"

echo ">> FRNN (CUDA build, a few minutes)"
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9"      # T4, A100, A10/RTX, L4
git clone -q --recursive https://github.com/lxxue/FRNN.git "$SPT/src/dependencies/FRNN"
(cd "$SPT/src/dependencies/FRNN/external/prefix_sum" && $PIP --no-build-isolation .)
(cd "$SPT/src/dependencies/FRNN" && $PIP --no-build-isolation .)

echo ">> import check"
(cd "$SPT" && "$ENV/bin/python" -c "
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
from src.utils import init_config; from src.transforms import instantiate_datamodule_transforms
cfg = init_config(overrides=['experiment=semantic/dales']); print('SPT config OK')
from src.dependencies.FRNN import frnn; print('FRNN OK')")

echo ">> saving snapshot to Drive (next sessions restore it in ~2-3 min)"
tar -czf "$SNAP" -C /content spt_env superpoint_transformer
ls -la "$SNAP"
echo ">> done"
