#!/bin/bash
# Local install of SPTinVisualizer V4 (Linux, or Windows via WSL2 Ubuntu). One folder holds everything.
#
#   export SPTIN_HOME=$HOME/sptin            # any folder with enough space
#   bash tools/setup_local.sh                # engine only (CPU), ~1.5 GB
#   bash tools/setup_local.sh --spt          # + SPT / DALES model (NVIDIA GPU), several GB more
#   SPTIN_SLIM=1 bash tools/setup_local.sh --spt   # same, removes the CUDA compiler after the one-time build
#
# Then classify:  bash tools/sptin.sh /path/to/file.las
set -euo pipefail
: "${SPTIN_HOME:?set SPTIN_HOME first, e.g.  export SPTIN_HOME=\$HOME/sptin}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$SPTIN_HOME"/{bin,envs,out,cache/experts,cache/ground,cache/models,results}
MM=$SPTIN_HOME/bin/micromamba
if [ ! -x "$MM" ]; then
  echo ">> micromamba (package manager, ~15 MB)"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$SPTIN_HOME" bin/micromamba
fi

ENG=$SPTIN_HOME/envs/engine
if "$ENG/bin/python" -c "import pdal, laspy, lazrs, numpy, scipy, pandas, skimage, matplotlib, pyproj, tqdm, yaml" 2>/dev/null; then
  echo ">> engine environment already installed"
else
  echo ">> engine environment: Python 3.11 + PDAL + numpy/scipy stack (~1.5 GB, a few minutes)"
  "$MM" create -y -q -p "$ENG" -c conda-forge python=3.11 pdal python-pdal numpy scipy pandas \
      scikit-image matplotlib-base laspy lazrs-python pyproj tqdm pyyaml lightgbm \
      overturemaps pyarrow shapely
  "$MM" clean -a -y >/dev/null 2>&1 || true
fi
if ! "$ENG/bin/python" -c "import lightgbm" 2>/dev/null; then   # environments made before 4.2.4
  "$MM" install -y -q -p "$ENG" -c conda-forge lightgbm
fi
if [ ! -x "$ENG/bin/overturemaps" ] || ! "$ENG/bin/python" -c "import pyarrow, shapely" 2>/dev/null; then   # ... before 4.5.0
  echo ">> building map tool (outlines of the world's buildings, small)"
  "$MM" install -y -q -p "$ENG" -c conda-forge overturemaps pyarrow shapely \
    || echo "!! the building map tool could not be installed: the classifier runs without the map"
fi
"$ENG/bin/python" -c "import pdal, laspy, lazrs, lightgbm; print('   engine OK: PDAL', pdal.__version__, '| laspy', laspy.__version__)"

if [ "${1:-}" = "--spt" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "!! no NVIDIA GPU visible (nvidia-smi missing): SPT needs one. On WSL2 install the Windows NVIDIA driver."
    exit 1
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  echo ">> SPT environment (PyTorch CUDA + SPT + FRNN build; 20-40 min the first time)"
  bash "$REPO/tools/setup_spt_env.sh"
fi
du -sh "$SPTIN_HOME"/envs/* "$SPTIN_HOME/spt_env" 2>/dev/null || true
echo ">> ready. Classify a file with:  bash tools/sptin.sh /path/to/file.las"
