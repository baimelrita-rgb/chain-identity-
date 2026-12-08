"""Shared evaluation for edge-scoring baselines (Euler, TGN) under the Path-GLR protocol.

``pair``: clean-stream scores keyed by (bucket, src host index, dst host index), bucket = (time - 1) // bucket_s.
``ch``: chain remote-auth links with columns t, user, chain_id, si, ti and ``score``.
Alert unit = user-day; thresholds give B alerting user-days per day on the validation days and on the clean
test days (equal false-alarm control). A chain is detected at its first link with score >= h whose user has not
already alerted on the clean stream that day.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from chainid.metrics import ChainResult, summarize

LANL = Path("data/processed/lanl")
SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
BUDGETS = [10, 100, 1000]
DAYS = range(1, 59)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def redteam_sanity(c, pair: pd.DataFrame, hosts: pd.Index, bucket_s: int) -> dict:
    """AUC/AP of the clean-stream scores for the real LANL red-team authentications (published setting)."""
    rt = c.execute(f"select distinct (time - 1) // {bucket_s} hr, src_host, dst_host from '{LANL}/redteam/*.parquet' "
                   "where src_host <> dst_host").df()
    rt["si"], rt["ti"] = hosts.get_indexer(rt.src_host.astype(str)), hosts.get_indexer(rt.dst_host.astype(str))
    per_day = 86400 // bucket_s
    m = pair[(pair.hr // per_day).isin(set(rt.hr // per_day))]
    m = m.merge(rt[["hr", "si", "ti"]].assign(red=1), on=["hr", "si", "ti"], how="left")
    y = m.red.fillna(0).to_numpy()
    return {"n_red_pairs": int(y.sum()), "n_pairs": len(m), "auc": round(float(roc_auc_score(y, m.s)), 4),
            "ap": round(float(average_precision_score(y, m.s)), 5)}


def evaluate(c, pair: pd.DataFrame, bucket_s: int, ch: pd.DataFrame, links: pd.DataFrame, hosts: pd.Index,
             res: dict) -> dict:
    c.register("pair", pair)
    c.register("hv", pd.DataFrame({"h": hosts, "i": np.arange(len(hosts))}))
    rec = []
    for d in DAYS:      # each user's running-max records per day -> first-alert time for any threshold
        rec.append(c.execute(f"""select src_user u, {d} d, time t, s from (
            select e.src_user, e.time, p.s, max(p.s) over (partition by e.src_user order by e.time
                   rows between unbounded preceding and 1 preceding) prev
            from '{LANL}/scores/day={d:02d}.parquet' e join hv a on e.src_host = a.h join hv b on e.dst_host = b.h
            join pair p on p.hr = (e.time - 1) // {bucket_s} and p.si = a.i and p.ti = b.i
            where e.src_host <> e.dst_host) where prev is null or s > prev""").df())
    rec = pd.concat(rec, ignore_index=True)
    umax = rec.groupby(["u", "d"]).s.max()
    (va, vb), (ta, tb) = SPLITS["val"], SPLITS["test"]
    dlev = umax.index.get_level_values(1)

    def thr(lo, hi):
        m = np.sort(umax[(dlev >= lo) & (dlev <= hi)].to_numpy())[::-1]
        return [float(m[B * (hi - lo + 1) - 1]) for B in BUDGETS]

    hs = {**{str(B): h for B, h in zip(BUDGETS, thr(va, vb))}, **{f"{B}eq": h for B, h in zip(BUDGETS, thr(ta, tb))}}
    ch = ch.assign(d=(ch.t - 1) // 86400 + 1)
    link_times = links.sort_values("t").groupby("chain_id").t.apply(list).to_dict()
    meta = links.groupby("chain_id")[["split", "is_decoy"]].first()
    tm = umax[(dlev >= ta) & (dlev <= tb)]
    per_chain = pd.DataFrame(index=meta.index)
    res["chains_with_remote_auth_link"] = round(float(meta.index.isin(ch.chain_id).mean()), 4)
    for key, h in hs.items():
        fa = rec[rec.s >= h].groupby(["u", "d"]).t.min()
        prior = fa.reindex(pd.MultiIndex.from_arrays([ch.user.astype(str), ch.d])).to_numpy()
        hit = (ch.score >= h) & ~(prior <= ch.t.to_numpy())
        first = ch[hit].groupby("chain_id").t.min()
        per_chain[f"t_detect@{key}"] = first.reindex(per_chain.index)
        res[f"h@{key}"] = round(h, 3)
        res[f"fp_test@{key}"] = round(float((tm >= h).sum() / (tb - ta + 1)), 1)
        for (sp, dec), g in meta.groupby(["split", "is_decoy"]):
            if sp == "train":
                continue
            sm = summarize([ChainResult(cid, link_times[cid], first.get(cid)) for cid in g.index])
            tag = f"{sp}{'_decoy' if dec else ''}"
            res[f"{tag}.recall@{key}"] = round(sm["chain_recall"], 4)
            res[f"{tag}.dpr@{key}"] = round(sm["mean_dpr_detected"], 4)
        log(f"budget {key}: h={h:.3f} test recall {res[f'test.recall@{key}']:.3f} fp/day {res[f'fp_test@{key}']}")
    res["_per_chain"] = per_chain.rename_axis("chain_id").reset_index()
    return res
