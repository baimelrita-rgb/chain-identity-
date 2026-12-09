#!/bin/bash
# Extra seeds for the label-free evidence (component e-values) and for TGN. Idempotent; WHAT=pcalc|tgn.
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=.venv/bin/python
for s in ${SEEDS:-1 2 3 4}; do
  if [ "$WHAT" = pcalc ] && [ ! -f runs/pathglr_seed${s}_pcalc_chains.parquet ]; then
    $PY scripts/run_pathglr.py --seed $s --evidence pcalc --rebuild-cache \
        --only "point(lam raw),point(lam'),no branching cost,a=0 L=4" --tag pcalc > runs/pathglr_seed${s}_pcalc.log 2>&1 \
      && echo "$(date +%H:%M) pcalc seed $s done" || echo "$(date +%H:%M) pcalc seed $s FAILED"
    rm -rf "data/pathglr/seed=${s}_pcalc"
  fi
  if [ "$WHAT" = tgn ] && [ ! -f runs/tgn_seed${s}_chains.parquet ]; then
    $PY scripts/run_tgn.py --seed $s > runs/tgn_seed$s.log 2>&1 \
      && echo "$(date +%H:%M) tgn seed $s done" || echo "$(date +%H:%M) tgn seed $s FAILED"
  fi
done
