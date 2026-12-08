"""E1 for the process-start links of the current benchmark: does the proc evidence learn replay artifacts?

    PYTHONPATH=src python scripts/run_proc_realism.py --seed 0

Injected proc links (test split, observed) vs real process starts of the same hosts (per-host stratified,
5x, test days 8-30, from the clean proc_scores). Three discriminators (GBDT, 5-fold CV AUC):
  * artifact: hour, weekday, global process popularity (days 1-7), activity of the same user and of the same
    host within +-1 h (clean auth + proc events, the event itself excluded). Replay should make these
    indistinguishable (target AUC ~ 0.5).
  * artifact, score-matched: same, after matching the real reference to the injected score deciles.
  * signal: the detector components s_hp, s_up, s_uh, s_time (carry the attack's weak signal by design).
Output: runs/proc_realism_seed{S}.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from chainid.realism import discriminator_auc, ks_tests

LANL = Path("data/processed/lanl")
SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
ART = ["hour", "wday", "proc_freq", "user_act_1h", "host_act_1h"]
SIG = ["s_hp", "s_up", "s_uh", "s_time"]


def days(sub, a, b):
    return "[" + ", ".join(f"'{LANL}/{sub}/day={d:02d}.parquet'" for d in range(a, b + 1)) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    ta, tb = SPLITS["test"]
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    links = pd.read_parquet(f"data/benchmark/seed={args.seed}/links.parquet")
    inj = links[(links.kind == "proc") & links.observed.astype(bool) & (links.split == "test")
                & links.score.notna()].rename(columns={"t": "time", "src": "host"})
    inj = inj[["time", "user", "host", "process", "score"] + SIG].reset_index(drop=True)
    inj["self"] = 0
    cnt = inj.groupby("host").size().rename("n").reset_index()
    c.register("cnt", cnt)
    real = c.execute(f"""select time, "user", host, process, score, {', '.join(SIG)}, 1 as self from (
        select x.*, cnt.n, row_number() over (partition by x.host order by hash(x.eid, {args.seed})) rk
        from read_parquet({days('proc_scores', ta, tb)}) x join cnt using (host)) where rk <= {args.k} * n""").df()
    # second reference: real process starts of the SAME accounts (any host). The host-stratified reference
    # mixes in the host's regular, typically very active users, so account-activity features also reflect
    # *who* is chosen as the chain user, not only *when* the injected event is placed.
    cnt_u = inj.groupby("user").size().rename("n").reset_index()
    c.register("cnt_u", cnt_u)
    real_u = c.execute(f"""select time, "user", host, process, score, {', '.join(SIG)}, 1 as self from (
        select x.*, cnt_u.n, row_number() over (partition by x."user" order by hash(x.eid, {args.seed})) rk
        from read_parquet({days('proc_scores', ta, tb)}) x join cnt_u using ("user")) where rk <= {args.k} * n""").df()
    real = pd.concat([real.assign(ref="host"), real_u.assign(ref="user")], ignore_index=True)
    # context features from the clean streams (the real event itself is subtracted via `self`)
    keys = pd.concat([inj[["user", "host"]], real[["user", "host"]]])
    c.register("ku", keys[["user"]].drop_duplicates())
    c.register("kh", keys[["host"]].drop_duplicates())
    src = f"""(select time, src_user as "user", src_host as host from read_parquet({days('scores', ta - 1, tb + 1)})
        union all select time, "user", host from read_parquet({days('proc_scores', ta - 1, tb + 1)}))"""
    c.execute(f'create table evu as select time, "user" from {src} semi join ku using ("user")')
    c.execute(f"create table evh as select time, host from {src} semi join kh using (host)")
    c.execute(f"""create table pf as select process, ln(1 + count(*)) proc_freq
        from read_parquet({days('proc', 1, 7)}) where action = 'Start' group by process""")

    def feats(df):
        df = df.reset_index(drop=True).assign(rid=lambda x: np.arange(len(x)))
        c.register("x", df[["rid", "time", "user", "host", "process", "self"]])
        f = c.execute("""
            with ua as (select x.rid, count(e.time) - any_value(x.self) n from x left join evu e
                          on e."user" = x."user" and e.time between x.time - 3600 and x.time + 3600 group by x.rid),
                 ha as (select x.rid, count(e.time) - any_value(x.self) n from x left join evh e
                          on e.host = x.host and e.time between x.time - 3600 and x.time + 3600 group by x.rid)
            select x.rid, ln(1 + ua.n) user_act_1h, ln(1 + ha.n) host_act_1h, coalesce(pf.proc_freq, 0) proc_freq
            from x join ua using (rid) join ha using (rid) left join pf using (process)""").df()
        c.unregister("x")
        df = df.merge(f, on="rid")
        df["hour"] = (df.time % 86400) // 3600
        df["wday"] = ((df.time - 1) // 86400) % 7
        return df

    ri, rr_all = feats(inj), feats(real)
    rr, ru = rr_all[rr_all.ref == "host"].copy(), rr_all[rr_all.ref == "user"].copy()
    users_ok = set(ru.user)
    riu = ri[ri.user.isin(users_ok)]
    res = {"n_injected": len(ri), "n_real": len(rr)}
    res["artifact_auc"] = discriminator_auc(rr, ri, ART, seed=args.seed)
    res["artifact_auc_per_feature"] = {f: discriminator_auc(rr, ri, [f], seed=args.seed) for f in ART}
    # score-matched reference: resample real events to the injected score deciles
    q = np.quantile(ri.score, np.linspace(0, 1, 11))
    rr["bin"], ri["bin"] = np.digitize(rr.score, q[1:-1]), np.digitize(ri.score, q[1:-1])
    rng = np.random.default_rng(args.seed)
    parts = []
    for b, g in ri.groupby("bin"):
        pool = rr[rr.bin == b]
        if len(pool):
            parts.append(pool.iloc[rng.integers(0, len(pool), len(g))])
    rm = pd.concat(parts)
    res["artifact_auc_score_matched"] = discriminator_auc(rm, ri, ART, seed=args.seed)
    res["user_stratified"] = {"n_injected": len(riu), "n_real": len(ru),
                              "artifact_auc": discriminator_auc(ru, riu, ART, seed=args.seed),
                              "per_feature": {f: discriminator_auc(ru, riu, [f], seed=args.seed) for f in ART},
                              "means_injected": riu[ART].mean().round(3).to_dict(),
                              "means_real": ru[ART].mean().round(3).to_dict()}
    res["signal_auc"] = discriminator_auc(rr, ri, SIG, seed=args.seed)
    res["artifact_plus_signal_auc"] = discriminator_auc(rr, ri, ART + SIG, seed=args.seed)
    res["ks_score_matched"] = ks_tests(rm, ri, ART)
    res["means"] = {"injected": ri[ART + SIG].mean().round(3).to_dict(),
                    "real": rr[ART + SIG].mean().round(3).to_dict()}
    Path(f"runs/proc_realism_seed{args.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
