#!/bin/bash
# Remaining experiments: ablations on seeds 2-4 (JOB=abl) and the path-breaking adversary on seeds 1-2 (JOB=adv).
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=.venv/bin/python
if [ "$JOB" = abl ]; then SEEDS="${SEEDS:-2 3 4}" scripts/run_ablations.sh; fi
if [ "$JOB" = adv ]; then
  CFG="point(lam raw),point(lam'),no branching cost,a=0 L=4"
  for s in ${SEEDS:-1 2}; do for p in 0 0.5 1; do
    tag=break$p; [ "$p" = 0 ] && tag=thr
    [ -f runs/pathglr_seed${s}_${tag}_chains.parquet ] && continue
    $PY scripts/run_pathglr.py --seed $s --rebuild-cache --break-p $p --only "$CFG" --tag $tag \
        > runs/pathglr_seed${s}_$tag.log 2>&1 && echo "$(date +%H:%M) adv seed $s p=$p done" || echo "$(date +%H:%M) adv seed $s p=$p FAILED"
    rm -rf data/pathglr/seed=${s}_break$p data/pathglr/seed=$s
  done; done
fi
