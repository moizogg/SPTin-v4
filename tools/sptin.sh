#!/bin/bash
# Classify one LAS/LAZ end to end on a local machine:  bash tools/sptin.sh /path/to/file.las
# 1 ground + height above ground (cached)  2 SPT/DALES on the GPU (skipped without GPU or SPT env)
# 3 classification with progress bar + ETA; the LAZ and a preview land in $SPTIN_HOME/results
set -euo pipefail
: "${SPTIN_HOME:?set SPTIN_HOME first (the folder used for setup_local.sh)}"
F=$(realpath "$1")
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
PY=$SPTIN_HOME/envs/engine/bin/python
export MPLBACKEND=Agg
echo "[1/3] ground + height above ground"
"$PY" -m tools.export_hag "$F" 2>&1 | grep -vE "PDAL Error" | tail -2
echo "[2/3] SPT (DALES)"
if [ -x "$SPTIN_HOME/spt_env/bin/python" ] && [ -f "$SPTIN_HOME/spt_env/.sptin_setup_complete" ] && command -v nvidia-smi >/dev/null 2>&1; then
  "$SPTIN_HOME/spt_env/bin/python" tools/run_dales.py "$F" 2>&1 | grep -vE "Warning|warn" | tail -4
else
  echo "   skipped (no SPT environment or no GPU): the engine still classifies, a bit weaker"
fi
echo "[3/3] classification"
"$PY" -m tools.classify "$F"
