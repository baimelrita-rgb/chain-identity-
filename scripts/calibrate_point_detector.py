"""Calibrate the point detectors' thresholds on validation days and evaluate the auth detector on LANL redteam events.

    PYTHONPATH=src python scripts/calibrate_point_detector.py [--scores data/processed/lanl/scores]

Splits come from configs/data.yaml. Threshold tau is set on the validation days with redteam events removed, for several alert budgets
(alerts per day). Reports, per split, how many redteam events the detector catches at each tau, plus the
percentile of each redteam event within the normal score distribution. Writes runs/point_detector.json,
which the injector uses (score percentiles -> signal strength; tau -> "sub-threshold").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

import yaml

SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
BUDGETS = [1000, 100, 10]                                         # alerts per day on benign traffic
PCTS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999]


def files(scores: Path, a: int, b: int) -> str:
    return "[" + ", ".join(f"'{scores}/day={d:02d}.parquet'" for d in range(a, b + 1)) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="data/processed/lanl/scores")
    ap.add_argument("--redteam", default="data/processed/lanl/redteam/*.parquet")
    ap.add_argument("--proc-scores", default="data/processed/lanl/proc_scores")
    ap.add_argument("--out", default="runs/point_detector.json")
    args = ap.parse_args()
    scores = Path(args.scores)
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    c.execute(f"create view rt as select distinct time, \"user\", src_host, dst_host from '{args.redteam}'")
    for name, (a, b) in SPLITS.items():
        c.execute(f"""create view {name} as
            select s.*, (r.time is not null) as is_rt, ((s.time - 1) // 86400 + 1) as day
            from read_parquet({files(scores, a, b)}) s
            left join rt r on s.time = r.time and s.src_user = r."user"
                          and s.src_host = r.src_host and s.dst_host = r.dst_host""")
    n_val_days = SPLITS["val"][1] - SPLITS["val"][0] + 1
    n_val = c.execute("select count(*) from val where not is_rt").fetchone()[0]
    # thresholds: the score exceeded by budget * days benign validation events
    taus = {}
    for budget in BUDGETS:
        q = 1 - budget * n_val_days / n_val
        taus[budget] = c.execute(f"select quantile_cont(score, {q}) from val where not is_rt").fetchone()[0]
    pct = c.execute(f"select quantile_cont(score, {PCTS}) from val where not is_rt").fetchone()[0]
    comp = {k: c.execute(f"select quantile_cont({k}, [0.5, 0.9, 0.99]) from val where not is_rt").fetchone()[0]
            for k in ["s_uh", "s_sd", "s_ctx", "s_time", "s_fan"]}
    result = {"n_val_benign": n_val, "val_days": n_val_days,
              "tau": {f"{b}_alerts_per_day": t for b, t in taus.items()},
              "benign_score_percentiles": dict(zip(map(str, PCTS), pct)),
              "benign_component_p50_p90_p99": comp, "splits": {}}
    for name in SPLITS:
        n_rt = c.execute(f"select count(*) from {name} where is_rt").fetchone()[0]
        n_all = c.execute(f"select count(*) from {name} where not is_rt").fetchone()[0]
        days = SPLITS[name][1] - SPLITS[name][0] + 1
        row = {"benign_events": n_all, "redteam_events_scored": n_rt}
        for b, t in taus.items():
            caught = c.execute(f"select count(*) from {name} where is_rt and score >= {t}").fetchone()[0]
            fp = c.execute(f"select count(*) from {name} where not is_rt and score >= {t}").fetchone()[0]
            row[f"{b}/day"] = {"redteam_recall": caught / n_rt if n_rt else None,
                               "benign_alerts_per_day": fp / days}
        # percentile of each redteam event among benign validation scores
        row["redteam_pct_quartiles"] = c.execute(f"""
            select quantile_cont(p, [0.0, 0.25, 0.5, 0.75, 1.0]) from (
              select (select avg((v.score < r.score)::int) from val v where not v.is_rt) p
              from {name} r where r.is_rt)""").fetchone()[0] if n_rt else None
        result["splits"][name] = row
    if Path(args.proc_scores).exists():          # process-start detector: thresholds and percentiles only
        a, b = SPLITS["val"]
        c.execute(f"create view pval as select * from read_parquet({files(Path(args.proc_scores), a, b)})")
        n_p = c.execute("select count(*) from pval").fetchone()[0]
        result["proc"] = {
            "n_val": n_p,
            "tau": {f"{bu}_alerts_per_day": c.execute(
                f"select quantile_cont(score, {1 - bu * n_val_days / n_p}) from pval").fetchone()[0]
                for bu in BUDGETS},
            "benign_score_percentiles": dict(zip(map(str, PCTS), c.execute(
                f"select quantile_cont(score, {PCTS}) from pval").fetchone()[0])),
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
