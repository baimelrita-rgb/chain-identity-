"""E1 - realism of injected chains (paper plan section 4.4).

    PYTHONPATH=src python scripts/run_e1.py --seed 0 --n-chains 2000

Steps: build context (history days 1-12) -> generate chains in the test window (days 13-30) from the core
template library -> write real+injected auth stream -> re-run the point detector on it -> analyse:
  * realized signal of every auth link (percentile among benign validation scores) and sub-threshold rates
  * discriminator test (GBDT, 5-fold CV AUC) on local features, both unmatched and score-matched
  * KS-tests on local features (score-matched)
  * proc/flow links: discriminator on local novelty features vs. history
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from chainid.benchmark import Context, _days, generate, save, write_injected
from chainid.injector import Template
from chainid.point_detector import RarityDetector
from chainid.realism import detectability, discriminator_auc, ks_tests

LANL = Path("data/processed/lanl")
# artifact features: raw fields the replay should leave indistinguishable
AUTH_RAW = ["auth_type", "logon_type", "outcome", "cred_switch", "remote", "hour", "wday"]
# signal features: rarity components (carry the attack's weak signal by design)
AUTH_FEATS = AUTH_RAW + ["s_uh", "s_sd", "s_ctx", "s_time", "s_fan"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def benign_val_scores(con) -> np.ndarray:
    v = con.execute(f"""select s.score from read_parquet([{', '.join(f"'{LANL}/scores/day={d:02d}.parquet'" for d in range(9, 13))}]) s
        anti join (select distinct time, "user", src_host, dst_host from '{LANL}/redteam/*.parquet') r
        on s.time = r.time and s.src_user = r."user" and s.src_host = r.src_host and s.dst_host = r.dst_host""").fetchnumpy()["score"]
    return np.sort(v)


def stratified(con, source_sql: str, key: str, inj: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Real events sampled per entity in proportion to that entity's injected events (k x per entity).

    Without this the reference is dominated by heavy users/hosts while chains spread evenly over entities,
    and the discriminator learns the entity mix instead of injection artifacts.
    """
    cnt = inj.groupby(key).size().rename("n").reset_index()
    con.register("cnt", cnt)
    df = con.execute(f"""select * exclude (rk, n) from (
        select x.*, cnt.n, row_number() over (partition by x.{key} order by hash(x.time, x.{key}, {seed})) rk
        from ({source_sql}) x join cnt using ({key})) where rk <= {k} * n""").df()
    con.unregister("cnt")
    return df


def add_time_feats(df):
    how = ((df.time - 1) % 604800) // 3600
    return df.assign(hour=how % 24, wday=how // 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-chains", type=int, default=2000)
    ap.add_argument("--out", default="data/benchmark")
    args = ap.parse_args()
    cfg_data = yaml.safe_load(open("configs/data.yaml"))["lanl"]
    excl = set(cfg_data["exclude_foothold_hosts"])
    out = Path(args.out) / f"e1_seed={args.seed}"
    lib = yaml.safe_load(open("templates/library.yaml"))
    templates = [Template.load(f"templates/{t}.yaml") for t in lib["core"]]

    log("building context")
    ctx = Context.build(LANL, (1, 12), (13, 30), sorted(excl), seed=args.seed)
    log(f"context: {len(ctx.users)} users")
    gen_cfg = dict(n_chains=args.n_chains, window=(13, 30), lengths=[3, 4, 5, 6], gaps_h=[6, 12, 24, 48, 72],
                   familiar_probs=[0.0, 0.5, 0.9, 1.0], seed=args.seed)
    chains, rows = generate(ctx, templates, exclude_hosts=excl, **gen_cfg)
    log(f"generated {len(chains)} chains: " + ", ".join(f"{k}={len(v)}" for k, v in rows.items()))
    save(out, chains, rows, {"generator": gen_cfg, "hist_days": [1, 12], "donor_days": [13, 30],
                             "templates": lib["core"]})
    write_injected(LANL, out, rows["auth"])
    log("re-scoring injected stream")
    RarityDetector(out / "auth", out / "scores").run(1, 30, log=lambda r: None)

    con = duckdb.connect()
    con.execute("set enable_progress_bar=false")
    ref = benign_val_scores(con)
    tau = json.load(open("runs/point_detector.json"))["tau"]
    con.register("inj", rows["auth"][["time", "src_user", "src_host", "dst_host", "chain_id"]])
    scores = f"read_parquet([{', '.join(f"'{out}/scores/day={d:02d}.parquet'" for d in range(13, 31))}])"
    links = con.execute(f"""select s.*, inj.chain_id from {scores} s join inj using (time, src_user, src_host, dst_host)""").df()
    links = links.drop_duplicates(["time", "src_user", "src_host", "dst_host"])
    links["pct"] = np.searchsorted(ref, links.score.to_numpy()) / len(ref)
    benign_sql = f"""select s.* from {scores} s anti join inj using (time, src_user, src_host, dst_host)
        anti join (select distinct time, "user" as src_user, src_host, dst_host from '{LANL}/redteam/*.parquet') r
        using (time, src_user, src_host, dst_host)"""
    real = stratified(con, benign_sql, "src_user", links, 20, args.seed)          # per-user reference pool
    con.register("cu", pd.DataFrame({"src_user": links.src_user.unique()}))
    base = con.execute(f"select * from ({benign_sql}) semi join cu using (src_user) "
                       f"using sample 100000 rows (reservoir, {args.seed})").df()      # realistic base rate
    real["pct"] = np.searchsorted(ref, real.score.to_numpy()) / len(ref)
    base["pct"] = np.searchsorted(ref, base.score.to_numpy()) / len(ref)
    links, real, base = add_time_feats(links), add_time_feats(real), add_time_feats(base)

    # matched reference: same remote flag and same score-percentile bin
    bins = np.unique(np.quantile(links.pct, np.linspace(0, 1, 21)))
    links["bin"] = np.clip(np.digitize(links.pct, bins[1:-1]), 0, len(bins))
    real["bin"] = np.clip(np.digitize(real.pct, bins[1:-1]), 0, len(bins))
    rng = np.random.default_rng(args.seed)
    matched = []
    for (b, r), g in links.groupby(["bin", "remote"]):
        pool = real[(real.bin == b) & (real.remote == r)]
        if len(pool):
            matched.append(pool.sample(min(len(pool), 3 * len(g)), random_state=int(rng.integers(1 << 31))))
    matched = pd.concat(matched)

    meta = pd.DataFrame([{"chain_id": c["chain_id"], "familiar_prob": c["familiar_prob"], "length": c["length"]}
                         for c in chains])
    lk = links.merge(meta, on="chain_id")
    chain_max = lk.groupby("chain_id").pct.max()
    res = {
        "reference": "per-entity stratified real events (auth: per user; proc: per host; flow: per source host), days 13-30",
        "n_chains": len(chains),
        "observed_fraction_by_kind": pd.DataFrame([l for c in chains for l in c["links"]])
                                       .groupby("kind")["observed"].mean().round(3).to_dict(), "n_auth_links_scored": len(links), "n_auth_links_injected": len(rows["auth"]),
        "auth_link_pct_quartiles": np.quantile(links.pct, [0, .25, .5, .75, 1]).round(4).tolist(),
        "auth_link_pct_median_by_familiar_prob": lk.groupby("familiar_prob").pct.median().round(4).to_dict(),
        "sub_threshold": {k: {"links_below": float((links.score < t).mean()),
                              "chains_all_links_below": float((links.groupby("chain_id").score.max() < t).mean())}
                          for k, t in tau.items()},
        "chain_max_link_pct_quartiles": np.quantile(chain_max, [0, .25, .5, .75, 1]).round(4).tolist(),
        # (1) artifact test - target AUC ~ 0.5
        "artifact_auc_auth_score_matched": discriminator_auc(matched, links, AUTH_RAW, seed=args.seed),
        "artifact_auc_auth_user_stratified": discriminator_auc(real, links, AUTH_RAW, seed=args.seed),
        "ks_raw_score_matched": ks_tests(matched, links, ["hour", "wday"]),
        # (2) single-link detectability by a supervised point detector (upper bound, realistic base rate)
        "detectability_auth_supervised": detectability(base, links, AUTH_FEATS, seed=args.seed),
        "ks_components_score_matched": ks_tests(matched, links, ["s_uh", "s_sd", "s_ctx", "s_time", "s_fan"]),
    }
    # proc / flow links: local novelty features against history days 1-12
    hist_proc = f"read_parquet([{', '.join(f"'{LANL}/proc/day={d:02d}.parquet'" for d in range(1, 13))}])"
    hist_flow = f"read_parquet({_days(LANL / 'flows', 1, 12)})"
    if len(rows["proc"]):
        con.execute(f"create table hp as select distinct host, process from {hist_proc} where action = 'Start'")
        con.execute(f"create table pf as select process, count(*) n from {hist_proc} group by process")
        def proc_feats(df):
            con.register("x", df[["time", "user", "host", "process"]])
            f = con.execute("""select x.time, (hp.host is null)::int new_host_proc, ln(1 + coalesce(pf.n, 0)) proc_freq
                from x left join hp on x.host = hp.host and x.process = hp.process left join pf on x.process = pf.process""").df()
            con.unregister("x")
            return add_time_feats(f)
        real_p = stratified(con, f"""select * from read_parquet({_days(LANL / 'proc', 13, 30)})
            where action = 'Start' and user like 'U%'""", "host", rows["proc"], 5, args.seed)
        rp, ip = proc_feats(real_p), proc_feats(rows["proc"])
        res["artifact_auc_proc"] = discriminator_auc(rp, ip, ["proc_freq", "hour", "wday"], seed=args.seed)
        res["detectability_proc_supervised"] = detectability(rp, ip, ["new_host_proc", "proc_freq", "hour", "wday"],
                                                             seed=args.seed)
    if len(rows["flow"]):
        con.execute(f"create table hf as select distinct src_host, dst_host from {hist_flow}")
        def flow_feats(df):
            con.register("x", df)
            f = con.execute("""select x.time, (hf.src_host is null)::int new_pair, ln(1 + x.bytes) lb, ln(1 + x.packets) lp,
                x.duration, x.protocol, (x.dst_port not like 'N%')::int known_port
                from x left join hf on x.src_host = hf.src_host and x.dst_host = hf.dst_host""").df()
            con.unregister("x")
            return add_time_feats(f)
        real_f = stratified(con, f"select * from read_parquet({_days(LANL / 'flows', 13, 30)})",
                            "src_host", rows["flow"], 5, args.seed)
        rf, iff = flow_feats(real_f), flow_feats(rows["flow"])
        raw = ["lb", "lp", "duration", "protocol", "known_port", "hour", "wday"]
        res["artifact_auc_flow"] = discriminator_auc(rf, iff, raw, seed=args.seed)
        res["detectability_flow_supervised"] = detectability(rf, iff, raw + ["new_pair"], seed=args.seed)
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/e1_seed{args.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
