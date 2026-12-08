"""Euler-style baseline (King & Huang, 2023): GCN per hourly snapshot + GRU, temporal link prediction.

    PYTHONPATH=src:scripts python scripts/run_euler.py --seed 0

Reimplementation of the Euler encoder/decoder on the LANL host graph (Euler's published LANL setting:
nodes = computers, edges = authentication src->dst, anomaly score of an edge = -log sigmoid(h_u . h_v)
with h = GRU state after the previous snapshot).
* Snapshots: 1 h; edges = distinct remote (src_host != dst_host) authentications of the clean stream.
* Encoder: learned node embedding -> 2-layer GCN (symmetric normalization, self loops) -> GRU over time.
* Training: clean train days 31-54, truncated BPTT over 24 snapshots, positives = next-hour edges,
  negatives = uniformly sampled node pairs, BCE; then one sequential pass over days 1-58 scores every edge.
* Evaluation: the same protocol as Path-GLR. Alert unit = user-day; thresholds give B alerting user-days per
  day on validation days (deployable) and on clean test days (equal false-alarm control). A chain is detected
  at its first event with score >= h whose user has not already alerted on the clean stream that day.
  Chain events are scored with the clean model state (isolated protocol). Euler only sees remote
  authentications; local auth and process links score -inf.
Output: runs/euler_seed{S}.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from chainid.metrics import ChainResult, summarize

LANL = Path("data/processed/lanl")
SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
BUDGETS = [10, 100, 1000]
DAYS = range(1, 59)
HOUR = 3600


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def con():
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    return c


class Euler(nn.Module):
    def __init__(self, n, d_emb=64, d=32):
        super().__init__()
        self.emb = nn.Embedding(n, d_emb)
        self.g1, self.g2 = nn.Linear(d_emb, d), nn.Linear(d, d)
        self.gru = nn.GRUCell(d, d)
        self.n = n

    def adj(self, src, dst):
        i = torch.cat([src, dst, torch.arange(self.n)])
        j = torch.cat([dst, src, torch.arange(self.n)])
        deg = torch.bincount(i, minlength=self.n).float()
        w = (deg[i] * deg[j]).rsqrt()
        return torch.sparse_coo_tensor(torch.stack([i, j]), w, (self.n, self.n)).coalesce()

    def step(self, src, dst, h):
        A = self.adj(src, dst)
        z = torch.relu(torch.sparse.mm(A, self.g1(self.emb.weight)))
        z = torch.sparse.mm(A, self.g2(z))
        return self.gru(z, h)

    @staticmethod
    def logit(h, u, v):
        return (h[u] * h[v]).sum(-1)


def load_snapshots(hosts: pd.Index):
    """{hour index: (src, dst) int64 arrays} of distinct remote auth pairs in the clean stream."""
    c, snaps = con(), {}
    c.register("hv", pd.DataFrame({"h": hosts, "i": np.arange(len(hosts))}))
    for d in DAYS:
        df = c.execute(f"""select distinct (time - 1) // {HOUR} hr, s.i si, t.i ti
            from '{LANL}/scores/day={d:02d}.parquet' e join hv s on e.src_host = s.h join hv t on e.dst_host = t.h
            where e.src_host <> e.dst_host""").df()
        for hr, g in df.groupby("hr"):
            snaps[int(hr)] = (torch.as_tensor(g.si.to_numpy().copy()), torch.as_tensor(g.ti.to_numpy().copy()))
    return snaps


def train(model, snaps, hours, epochs, seed, bptt=24, max_pos=20000):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    empty = (torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    for ep in range(epochs):
        h = torch.zeros(model.n, model.gru.hidden_size)
        tot = 0.0
        for k in range(0, len(hours) - 1, bptt):
            h = h.detach()
            loss = 0.0
            for hr in hours[k:k + bptt]:
                h = model.step(*snaps.get(hr, empty), h)
                pu, pv = snaps.get(hr + 1, empty)
                if len(pu) == 0:
                    continue
                if len(pu) > max_pos:
                    sel = torch.randperm(len(pu), generator=g)[:max_pos]
                    pu, pv = pu[sel], pv[sel]
                nu = torch.randint(0, model.n, (len(pu),), generator=g)
                nv = torch.randint(0, model.n, (len(pu),), generator=g)
                lg = torch.cat([model.logit(h, pu, pv), model.logit(h, nu, nv)])
                y = torch.cat([torch.ones(len(pu)), torch.zeros(len(pu))])
                loss = loss + lossf(lg, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        log(f"epoch {ep}: loss {tot / max(1, len(hours) // bptt):.4f}")


@torch.no_grad()
def score_all(model, snaps, hours, queries):
    """queries: {hour: (src, dst)} -> {hour: -log sigmoid score} using the state after hour-1."""
    out = {}
    h = torch.zeros(model.n, model.gru.hidden_size)
    empty = (torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
    for hr in hours:
        q = queries.get(hr)
        if q is not None:
            out[hr] = -nn.functional.logsigmoid(model.logit(h, *q)).numpy()
        h = model.step(*snaps.get(hr, empty), h)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    c = con()
    links = pd.read_parquet(f"data/benchmark/seed={args.seed}/links.parquet")
    hosts = pd.Index(c.execute(f"""select distinct x from (select src_host x from '{LANL}/scores/*.parquet'
        union select dst_host from '{LANL}/scores/*.parquet')""").df().x.astype(str))
    hosts = hosts.append(pd.Index(pd.unique(pd.concat([links.src, links.dst]).dropna().astype(str))).difference(hosts))
    log(f"{len(hosts):,} hosts; loading hourly snapshots")
    snaps = load_snapshots(hosts)
    hours = list(range(0, 58 * 24))
    tra, trb = SPLITS["train"]
    model = Euler(len(hosts))
    train(model, snaps, list(range((tra - 1) * 24, trb * 24)), args.epochs, args.seed)
    # every clean remote pair is a query of its own hour; chain remote auth links too
    ch = links[(links.kind == "auth") & links.observed.astype(bool) & (links.src != links.dst)].copy()
    ch["hr"] = (ch.t - 1) // HOUR
    ch["si"], ch["ti"] = hosts.get_indexer(ch.src.astype(str)), hosts.get_indexer(ch.dst.astype(str))
    queries = {}
    for hr in hours:
        su, sv = snaps.get(hr, (torch.zeros(0, dtype=torch.long),) * 2)
        g = ch[ch.hr == hr]
        queries[hr] = (torch.cat([su, torch.as_tensor(g.si.to_numpy())]),
                       torch.cat([sv, torch.as_tensor(g.ti.to_numpy())]))
    log("scoring days 1-58")
    sc = score_all(model, snaps, hours, queries)
    pair = []
    for hr, s in sc.items():
        n_clean = len(snaps.get(hr, ((),))[0])
        u, v = queries[hr]
        pair.append(pd.DataFrame({"hr": hr, "si": u[:n_clean].numpy(), "ti": v[:n_clean].numpy(), "s": s[:n_clean]}))
        g = ch[ch.hr == hr]
        ch.loc[g.index, "score_euler"] = s[n_clean:]
    pair = pd.concat(pair, ignore_index=True)
    # sanity check against the published setting: the real LANL red-team authentications
    rt = c.execute(f"select distinct (time - 1) // {HOUR} hr, src_host, dst_host from '{LANL}/redteam/*.parquet' "
                   "where src_host <> dst_host").df()
    rt["si"], rt["ti"] = hosts.get_indexer(rt.src_host.astype(str)), hosts.get_indexer(rt.dst_host.astype(str))
    m = pair.merge(rt[["hr", "si", "ti"]].assign(red=1), on=["hr", "si", "ti"], how="left")
    m["red"] = m.red.fillna(0)
    days_rt = set((rt.hr // 24).unique())
    mm = m[(m.hr // 24).isin(days_rt)]
    from sklearn.metrics import roc_auc_score, average_precision_score
    redteam = {"n_red_pairs": int(mm.red.sum()), "n_pairs": len(mm),
               "auc": round(float(roc_auc_score(mm.red, mm.s)), 4),
               "ap": round(float(average_precision_score(mm.red, mm.s)), 5)}
    log("red-team sanity check", redteam)
    # clean events -> user-day max and the user's running-max records (first-alert time for any threshold)
    c.register("pair", pair)
    c.register("hv", pd.DataFrame({"h": hosts, "i": np.arange(len(hosts))}))
    rec = []
    for d in DAYS:
        rec.append(c.execute(f"""select src_user u, {d} d, time t, s from (
            select e.src_user, e.time, p.s, max(p.s) over (partition by e.src_user order by e.time
                   rows between unbounded preceding and 1 preceding) prev
            from '{LANL}/scores/day={d:02d}.parquet' e join hv a on e.src_host = a.h join hv b on e.dst_host = b.h
            join pair p on p.hr = (e.time - 1) // {HOUR} and p.si = a.i and p.ti = b.i
            where e.src_host <> e.dst_host) where prev is null or s > prev""").df())
    rec = pd.concat(rec, ignore_index=True)
    umax = rec.groupby(["u", "d"]).s.max()
    (va, vb), (ta, tb) = SPLITS["val"], SPLITS["test"]

    def thr(lo, hi):
        m = np.sort(umax[(umax.index.get_level_values(1) >= lo) & (umax.index.get_level_values(1) <= hi)].to_numpy())[::-1]
        return [float(m[B * (hi - lo + 1) - 1]) for B in BUDGETS]

    hs = {**{str(B): h for B, h in zip(BUDGETS, thr(va, vb))}, **{f"{B}eq": h for B, h in zip(BUDGETS, thr(ta, tb))}}
    ch["d"] = (ch.t - 1) // 86400 + 1
    link_times = links.sort_values("t").groupby("chain_id").t.apply(list).to_dict()
    meta = links.groupby("chain_id")[["split", "is_decoy"]].first()
    tm = umax[(umax.index.get_level_values(1) >= ta) & (umax.index.get_level_values(1) <= tb)]
    res = {"seed": args.seed, "epochs": args.epochs, "n_hosts": len(hosts), "redteam_sanity": redteam,
           "chains_with_remote_auth_link": round(float(meta.index.isin(ch.chain_id).mean()), 4)}
    for key, h in hs.items():
        fa = rec[rec.s >= h].groupby(["u", "d"]).t.min()
        prior = fa.reindex(pd.MultiIndex.from_arrays([ch.user.astype(str), ch.d])).to_numpy()
        hit = (ch.score_euler >= h) & ~(prior <= ch.t.to_numpy())
        first = ch[hit].groupby("chain_id").t.min()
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
    Path(f"runs/euler_seed{args.seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
