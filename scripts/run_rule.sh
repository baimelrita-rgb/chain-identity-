#!/bin/bash
# Rule-based rare-edge path baseline (Latte/Hopper-style) on the LANL benchmark seeds given in SEEDS.
cd "$(dirname "$0")/.."
for s in $SEEDS; do
  [ -f runs/pathglr_seed${s}_rule.json ] && continue
  PYTHONPATH=src:scripts .venv/bin/python scripts/run_pathglr.py --seed $s --evidence rule --rebuild-cache \
    --only "rare-edge path count" --tag rule > runs/pathglr_seed${s}_rule.log 2>&1
  rm -rf "data/pathglr/seed=${s}_rule"
  echo "$(date +%H:%M) rule seed $s done" >> runs/gaps.log
done
