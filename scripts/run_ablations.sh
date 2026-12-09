#!/bin/bash
# Idempotent v3 ablation queue (self-normalization, write cost beta, branching cost alpha) over seeds 0-4.
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=.venv/bin/python
ABL="no self-normalization,b=0 (no write cost),a=0 b=2,a=0.25,a=0.5,a=1.0"
for s in ${SEEDS:-0 1 2 3 4}; do
  [ -f runs/pathglr_seed${s}_abl3_chains.parquet ] && continue
  $PY scripts/run_pathglr.py --seed $s --rebuild-cache --only "$ABL" --tag abl3 > runs/pathglr_seed${s}_abl3.log 2>&1 \
    && echo "$(date +%H:%M) ablations seed $s done" || echo "$(date +%H:%M) ablations seed $s FAILED"
  rm -rf data/pathglr/seed=$s
done
