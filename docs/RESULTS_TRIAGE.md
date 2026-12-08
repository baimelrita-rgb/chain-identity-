# Post-alert triage, auth-only ablation and proc realism (seed 0)

Scripts: `scripts/run_triage.py`, `scripts/run_pathglr.py --kinds auth`, `scripts/run_proc_realism.py`.
Raw outputs: `runs/triage_seed0.{json,csv}`, `runs/pathglr_seed0_authonly.{json,csv}`, `runs/proc_realism_seed0.json`.

## 1. Two-stage pipeline: Path-GLR (stage 1 at K*B alerts/day) -> triage (B alerts/day reach the analyst)

Test chain recall, equal false-alarm control (exactly B benign alerts/day after triage).

| B/day | K | stage 2 | recall | decoy recall | DPR |
|---|---|---|---|---|---|
| 10 | 1 | none (Path-GLR) | 19.7% | 5.9% | 0.64 |
| 10 | 10 | none (W at first crossing) | 28.7% | 10.0% | 0.62 |
| 10 | 10 | rule: novelty first | 34.3% | 12.4% | 0.59 |
| 10 | 10 | **learned triage** | **42.7%** | 16.7% | 0.59 |
| 100 | 1 | none (Path-GLR) | 42.9% | 16.8% | 0.59 |
| 100 | 10 | none | 41.9% | 16.6% | 0.59 |
| 100 | 10 | rule: novelty first | 38.8% | 16.7% | 0.57 |
| 100 | 10 | **learned triage** | **58.9%** | 28.8% | 0.54 |

* Recurrence is what separates them. At B=10/K=10, 64% of benign stage-1 alerts come from users who alerted in the
  previous 28 days (chains: 5.6%), and 93% hit a dst host that alerted before (chains: 4.3%).
* Permutation importance (AUC drop) ranks src-host recurrence, dst-host recurrence, (user,dst) edge recurrence,
  the user's historical max W and W highest. lam, hop count and identity switch barely matter at this stage.
* The K=10 "none" row differs from K=1 because each user-day is judged once, at its first crossing. That is a
  different alert rule and accounts for part of the gain at B=10, so the triage gain is measured against it
  (28.7 -> 42.7).
* Deployable (val-calibrated) stage-2 thresholds are miscalibrated: 22 fp/day at B=10 and 207 at B=100. Only 4 val
  days are available, so calibration needs a longer or rolling window.

**Caveats (must be tested before the paper claims this).**
(a) Chain dst/footholds come from the generator. If it under-samples chronically alerting hosts (DCs, file servers),
the recurrence features partly learn the generator's host choice. Next: a stress test restricted to chains whose
hosts/users are recurrent alerters, plus an adversary that deliberately picks noisy hosts ("hide in the noise").
(b) lam was trained on train chains and the triage on train chain alerts, so the triage positives are in-sample.
(c) Single seed.

LLM-based triage: LANL entities are anonymized IDs (U123, C456, P789), so an LLM has no semantic content
(process names, command lines, host roles) to reason over. Its testable equivalent here is the structured
learned triage above. An LLM is relevant for real deployments: explaining the path, summarizing for the analyst,
ATT&CK mapping. On LANL it would only be an un-reproducible re-ranker, so it is listed as future work / a
qualitative case study (e.g. CERT, which has file names and URLs).

## 2. Auth-only Path-GLR (proc stream removed from engine and evidence)

| method | test recall @10 / 100 / 1000 (equal FA) | val-calibrated @10/100/1000 |
|---|---|---|
| point(lam') auth+proc | 12.5 / 27.4 / 55.1 | 13.5 / 25.1 / 55.8 |
| point(lam') auth-only | 1.0 / 12.4 / 39.0 | 2.1 / 10.4 / 38.4 |
| Path-GLR auth+proc | 19.7 / 42.9 / 60.3 | 23.7 / 43.2 / 56.2 |
| Path-GLR auth-only | 14.4 / 18.9 / 40.7 | 18.5 / 32.3 / 37.9 |
| user-CUSUM auth-only | 0.05 / 0.45 / 15.5 | |

Path-GLR's advantage over point detection survives without proc (14.4 vs 1.0 at 10/day, 18.9 vs 12.4 at 100/day),
but a large part of the absolute recall comes from the proc stream. Hence the proc realism check below.

## 3. Proc injection realism

Injected proc links (test, n=6,310) vs host-stratified real process starts (n=27,384); GBDT 5-fold CV AUC.

| feature set | AUC |
|---|---|
| artifact: hour, weekday, process popularity, user/host activity +-1 h | 0.735 (score-matched 0.785) |
| per feature: user activity +-1 h | 0.671 |
| per feature: host activity | 0.593 |
| per feature: hour / weekday / popularity | 0.54 / 0.55 / 0.51 |
| signal: s_hp, s_up, s_uh, s_time | 0.744 |

Main artifact: injected process starts happen while the account is less active (mean log activity 3.4 vs 4.4).
Proc times are replayed from the host's activity, not the user's session, so the event lacks its natural session
burst. lam does not see activity features, so Path-GLR cannot exploit this directly. A session-aware baseline
could, however, and it makes proc links less realistic than auth links (auth artifact AUC 0.60-0.64).
Fix for the next benchmark version: replay proc times from the chain user's activity on the (src) host, or
inject a short session burst. In the meantime, report auth-only results alongside.
