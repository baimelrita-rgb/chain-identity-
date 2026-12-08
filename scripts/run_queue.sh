#!/bin/bash
# Idempotent experiment queue: every step is skipped when its output exists, so the queue can be relaunched
# after an interruption and resumes where it stopped.
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts
PY=.venv/bin/python
MAIN="point(lam raw),point(lam'),user-CUSUM,no branching cost,a=0 L=4"
step() { echo "$(date +%H:%M:%S) STEP $*"; }

if [ ! -f runs/pathglr_seed0_authonly_chains.parquet ]; then
  $PY scripts/run_pathglr.py --seed 0 --kinds auth --rebuild-cache --only "point(lam'),no branching cost,user-CUSUM" \
      --tag authonly > runs/pathglr_seed0_authonly.log 2>&1 || step "authonly FAILED"
  rm -rf data/pathglr/seed=0_auth; step "auth-only seed 0 done"
fi
for s in 1 2 3 4; do
  if [ ! -f data/benchmark/seed=$s/summary.json ]; then
    rm -rf data/benchmark/seed=$s
    $PY scripts/build_benchmark.py --seed $s > runs/build_benchmark_seed$s.log 2>&1 || { step "build $s FAILED"; continue; }
    rm -rf data/benchmark/seed=$s/scores data/benchmark/seed=$s/proc_scores; step "build seed $s done"
  fi
  [ -f runs/proc_realism_seed$s.json ] || $PY scripts/run_proc_realism.py --seed $s > runs/proc_realism_seed$s.log 2>&1
  if [ ! -f runs/pathglr_seed${s}_main_chains.parquet ]; then
    $PY scripts/run_pathglr.py --seed $s --rebuild-cache --only "$MAIN" --tag main > runs/pathglr_seed${s}_main.log 2>&1 \
      || step "pathglr $s FAILED"
    step "pathglr seed $s done"
  fi
  if [ ! -f runs/triage_seed$s.json ]; then
    [ -f data/pathglr/seed=$s/day=58.npz ] || $PY scripts/run_pathglr.py --seed $s --rebuild-cache --only "point(lam')" \
      --tag cache > /dev/null 2>&1
    $PY scripts/run_triage.py --seed $s > runs/triage_seed$s.log 2>&1 || step "triage $s FAILED"
    step "triage seed $s done"
  fi
  rm -rf data/pathglr/seed=$s
done
if [ ! -f runs/pathglr_seed0_main_chains.parquet ]; then
  $PY scripts/run_pathglr.py --seed 0 --rebuild-cache --only "$MAIN" --tag main > runs/pathglr_seed0_main.log 2>&1 \
    || step "pathglr 0 FAILED"
  rm -rf data/pathglr/seed=0; step "pathglr seed 0 per-chain done"
fi
for s in 0 1 2 3 4; do
  [ -f runs/euler_seed${s}_chains.parquet ] || { $PY scripts/run_euler.py --seed $s > runs/euler_seed$s.log 2>&1 || step "euler $s FAILED"; step "euler $s done"; }
done
[ -f runs/tgn_seed0_chains.parquet ] || { $PY scripts/run_tgn.py --seed 0 > runs/tgn_seed0.log 2>&1 || step "tgn FAILED"; step "tgn done"; }
step "QUEUE DONE"
