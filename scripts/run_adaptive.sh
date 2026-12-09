#!/bin/bash
# Adaptive (path-breaking) adversary on seed 0: probability p of switching to unlinked identity/hosts per step.
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=.venv/bin/python
CFG="point(lam raw),point(lam'),no branching cost,a=0 L=4"
for p in ${PS:-0.25 0.5 1}; do
  [ -f runs/pathglr_seed0_break${p}_chains.parquet ] && continue
  $PY scripts/run_pathglr.py --seed 0 --rebuild-cache --break-p $p --only "$CFG" --tag break$p \
      > runs/pathglr_seed0_break$p.log 2>&1 && echo "$(date +%H:%M) break $p done" || echo "$(date +%H:%M) break $p FAILED"
  rm -rf data/pathglr/seed=0_break$p
done
