#!/bin/bash
# Colab setup for dev/ experiments: engine + SPT, everything in SPTIN_HOME=/content.
# MyDrive/sptin_cache is only read (saved SPT environment, weights, SPT results); nothing is written to Drive.
#   bash dev/colab_setup.sh [stem ...]     # stems: files whose saved SPT result should be reused
set -uo pipefail
: "${SPTIN_HOME:?set SPTIN_HOME=/content first}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
OLD=${SPTIN_OLD_CACHE:-/content/drive/MyDrive/sptin_cache}
NEW=$SPTIN_HOME/cache
LOG=$SPTIN_HOME/setup.log
mkdir -p "$NEW/models" "$NEW/experts"
[ -s "$OLD/models/spt-2_dales.ckpt" ] && [ ! -s "$NEW/models/spt-2_dales.ckpt" ] && cp "$OLD/models/spt-2_dales.ckpt" "$NEW/models/"
if [ -s "$OLD/spt_env_snapshot.tar.gz" ]; then
  ln -sfn "$OLD/spt_env_snapshot.tar.gz" "$NEW/spt_env_snapshot.tar.gz"
  echo "saved SPT environment found on Drive: it will be restored"
else
  echo "no saved SPT environment on Drive: it will be built, 20-40 min"
fi
for s in "$@"; do
  f=$OLD/experts/${s}_dales_probs_f16.npy
  if [ -s "$f" ] && [ ! -s "$NEW/experts/${s}_dales_probs_f16.npy" ]; then
    echo "saved SPT result found for $s"
    cp "$f" "$NEW/experts/"
  fi
done
bash "$REPO/tools/setup_local.sh" --spt > "$LOG" 2>&1 &
p=$!
while kill -0 "$p" 2>/dev/null; do
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$p" 2>/dev/null && sleep 1; done
  echo "   setup ${SECONDS} s | $(tail -n 1 "$LOG" | cut -c1-110)"
done
if wait "$p"; then echo "setup OK"; else echo "SETUP FAILED, last lines:"; tail -n 25 "$LOG"; exit 1; fi
