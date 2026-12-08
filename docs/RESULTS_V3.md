# Benchmark v3 results (seed 0)

v3 changes the proc injection: process-start times are replayed from the account's own real process starts.
v1 used the host's times and v2 the account's LogOn times; both left a timing artifact and inflated s_time.
v1/v2 numbers in RESULTS_PATHGLR.md / RESULTS_TRIAGE.md are superseded.

## Proc realism (GBDT 5-fold AUC, injected vs real; `runs/proc_realism_seed0.json`)
| | v1 | v2 | v3 |
|---|---|---|---|
| artifact features, host-stratified | 0.735 | 0.779 | 0.739 |
| artifact, same-user reference | - | 0.762 | 0.705 |
| account activity +-1 h (same users) | - | 0.659 | **0.551** |
| s_time mean, injected vs real | 4.88 vs 3.88 | 5.48 vs 3.88 | 4.28 vs 3.87 |
The remaining artifact is mainly host activity (0.60-0.62): the account acts on a host that is not its usual
one, at a moment that is quiet there. This is partly inherent to lateral movement. Auth links: 0.60-0.64.

## Main results, test chain recall at equal false alarms (B benign alerting user-days per test day)
| method | @10 | @100 | @1000 | DPR@100 | recall50@100 | decoy@100 |
|---|---|---|---|---|---|---|
| Euler (GCN+GRU link prediction, reimpl.) | 0.2% | 1.6% | 8.2% | 0.52 | | |
| TGN (memory + temporal attention, PyG) | 0.1% | 0.5% | 9.9% | 0.39 | | |
| point(lam raw) | 1.6% | 22.2% | 54.8% | 0.65 | 8.0% | 9.1% |
| point(lam') | 3.1% | 25.5% | 54.4% | 0.61 | 10.7% | 10.7% |
| user-CUSUM(lam') | 0.05% | 1.5% | 34.1% | | | |
| **Path-GLR** (a=0, b=log 3, L=8) | **33.8%** | **42.8%** | 53.9% | 0.60 | 18.2% | 16.7% |
| Path-GLR L=4 | 21.7% | 43.9% | 57.3% | 0.60 | 18.7% | 16.2% |
Val-calibrated (deployable): Path-GLR 36.4 / 46.0 / 51.0 vs point(lam') 6.1 / 22.2 / 54.4.

Sanity check on the real LANL red-team authentications (published setting): Euler AUC 0.90 / AP 0.001, TGN AUC
0.94 / AP 0.0008, so both implementations work. Both are edge-level link predictors (10-min buckets for TGN). It fails on the chains because they mostly use familiar edges (familiar_prob) that a
link predictor considers likely. Euler only sees remote auth links (77% of chains have one).

## Post-alert triage (equal FA, B alerts/day reach the analyst; stage 1 at K*B)
| B | K | stage 2 | all test | noisy chains* | quiet chains | decoy |
|---|---|---|---|---|---|---|
| 10 | 1 | none (Path-GLR) | 33.8% | 32.9% | 33.8% | 12.1% |
| 10 | 10 | none (first crossing) | 32.8% | 33.9% | 32.7% | 12.2% |
| 10 | 10 | rule: novelty first | 31.8% | **16.4%** | 33.4% | 12.2% |
| 10 | 10 | learned triage | **42.9%** | **46.7%** | 42.5% | 17.0% |
| 100 | 1 | none (Path-GLR) | 43.3% | 49.7% | 42.6% | 17.1% |
| 100 | 10 | rule: novelty first | 34.9% | 27.9% | 42.9% | 14.9% |
| 100 | 10 | learned triage | **58.0%** | **62.3%** | 53.1% | 26.3% |
\* noisy = the chain touches a user or host that alerted on the clean stream in the 28 days before it started
(10% of test chains at B=10/K=10, 53% at B=100/K=10).

Stress test: the recurrence *rule* collapses on chains that hide in noisy entities, but the learned triage does
not. It improves noisy chains as much as quiet ones, so its gain is not just "suppress repeat offenders".
Remaining caveat: this is a stratification of generated chains, not an adaptive adversary.

## Auth-only ablation on v3 (proc stream removed from engine and evidence)
| method | equal FA @10 / 100 / 1000 | val-calibrated @10 / 100 / 1000 |
|---|---|---|
| point(lam') auth-only | 1.3 / 15.2 / 40.1 | 1.5 / 12.8 / 40.2 |
| user-CUSUM auth-only | 0.05 / 0.4 / 15.9 | |
| **Path-GLR auth-only** | **19.9 / 32.5 / 42.3** | 28.1 / 35.0 / 37.7 |
| Path-GLR auth+proc | 33.8 / 42.8 / 53.9 | 36.4 / 46.0 / 51.0 |
Path-GLR's advantage over point detection holds without proc (x15 at 10/day, x2 at 100/day). Proc adds
recall at every budget.

## Label-free evidence (seed 0; no attack labels; e-value calibrators of benign p-values)
| evidence | method | equal FA @10 / 100 / 1000 | red-team user-days @10 / 100 / 1000 |
|---|---|---|---|
| sum-score p-value | point(raw) | 0.3 / 10.5 / 34.4 | 2.2 / 47.5 / 91.7 |
| sum-score p-value | point(lam') | 0.5 / 10.2 / 36.3 | 0 / 17.1 / 60.8 |
| sum-score p-value | Path-GLR L=8 | 3.3 / 8.5 / 39.4 | 0 / 1.7 / 44.2 |
| sum-score p-value | Path-GLR L=4 | 4.3 / 23.0 / 45.3 | 0.6 / 8.8 / 61.3 |
| per-component e-value mean | point(raw) | 0.7 / 3.3 / 50.2 | 9.4 / 37.6 / 87.9 |
| per-component e-value mean | point(lam') | 0.4 / 4.5 / 36.1 | 0 / 12.2 / 51.9 |
| per-component e-value mean | **Path-GLR L=8** | **4.8 / 22.4 / 46.1** | 0.6 / 5.0 / 55.8 |
| learned (reference) | Path-GLR L=8 | 33.8 / 42.8 / 53.9 | |
Path accumulation keeps a large relative gain without labels (x7-14 at 10/day, x2-5 at 100/day), but the absolute
level comes largely from the learned evidence. Label-free point detectors catch the loud red team best.
