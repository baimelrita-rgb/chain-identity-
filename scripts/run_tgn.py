"""TGN baseline (Rossi et al., 2020) on the LANL host graph, following the PyG reference implementation.

    PYTHONPATH=src:scripts python scripts/run_tgn.py --seed 0

* Events: remote authentications (src_host != dst_host) of the clean stream, merged per 10-minute bucket and
  host pair (time = first event of the bucket, message = log(1 + #auths in the bucket)); about 33M events.
* Model: TGNMemory (GRU memory, identity message, last aggregator) + one TransformerConv layer over the 10 most
  recent neighbours + MLP link predictor; trained on the clean train days 31-54 with one random negative
  destination per event (BCE). TGN has a long-horizon memory, the property our method relies on.
* Scoring: one sequential pass over days 1-58 in time-ordered batches. Every event is scored (anomaly =
  -log sigmoid(link logit)) with the memory *before* its batch updates it. Chain remote-auth links are scored with
  the memory at their time but never inserted (isolated protocol).
* Evaluation: chainid.edge_eval (same alert protocol as Path-GLR and Euler) and the red-team sanity check.
Output: runs/tgn_seed{S}.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader, TGNMemory

from chainid.edge_eval import DAYS, LANL, SPLITS, evaluate, log, redteam_sanity

BUCKET = 600


class GraphAttentionEmbedding(nn.Module):
    def __init__(self, in_channels, out_channels, msg_dim, time_enc):
        super().__init__()
        self.time_enc = time_enc
        self.conv = TransformerConv(in_channels, out_channels // 2, heads=2, dropout=0.1,
                                    edge_dim=msg_dim + time_enc.out_channels)

    def forward(self, x, last_update, edge_index, t, msg):
        rel_t = (last_update[edge_index[0]] - t).to(x.dtype)
        return self.conv(x, edge_index, torch.cat([self.time_enc(rel_t), msg], dim=-1))


class LinkPredictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.src, self.dst, self.out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)

    def forward(self, zs, zd):
        return self.out(torch.relu(self.src(zs) + self.dst(zd))).squeeze(-1)


def load_events(hosts: pd.Index):
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    c.register("hv", pd.DataFrame({"h": hosts, "i": np.arange(len(hosts))}))
    out = []
    for d in DAYS:
        out.append(c.execute(f"""select (e.time - 1) // {BUCKET} b, a.i si, z.i ti, min(e.time) t, count(*) n
            from '{LANL}/scores/day={d:02d}.parquet' e join hv a on e.src_host = a.h join hv z on e.dst_host = z.h
            where e.src_host <> e.dst_host group by all""").df())
    ev = pd.concat(out, ignore_index=True).sort_values(["t", "si", "ti"], kind="stable").reset_index(drop=True)
    return ev


class TGN:
    def __init__(self, n, d=64, msg_dim=1, n_neighbors=10):
        self.memory = TGNMemory(n, msg_dim, d, d, message_module=IdentityMessage(msg_dim, d, d),
                                aggregator_module=LastAggregator())
        self.gnn = GraphAttentionEmbedding(d, d, msg_dim, self.memory.time_enc)
        self.pred = LinkPredictor(d)
        self.loader = LastNeighborLoader(n, size=n_neighbors)
        self.assoc = torch.empty(n, dtype=torch.long)
        self.params = set(self.memory.parameters()) | set(self.gnn.parameters()) | set(self.pred.parameters())

    def reset(self):
        self.memory.reset_state()
        self.loader.reset_state()

    def train_mode(self, on: bool):
        for m in (self.memory, self.gnn, self.pred):
            m.train(on)

    def embed(self, nodes, T, MSG):
        n_id, edge_index, e_id = self.loader(nodes)
        self.assoc[n_id] = torch.arange(n_id.size(0))
        z, last_update = self.memory(n_id)
        z = self.gnn(z, last_update, edge_index, T[e_id], MSG[e_id])
        return z

    def logits(self, z, s, d):
        return self.pred(z[self.assoc[s]], z[self.assoc[d]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    links = pd.read_parquet(f"data/benchmark/seed={args.seed}/links.parquet")
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    hosts = pd.Index(c.execute(f"""select distinct x from (select src_host x from '{LANL}/scores/*.parquet'
        union select dst_host from '{LANL}/scores/*.parquet')""").df().x.astype(str))
    hosts = hosts.append(pd.Index(pd.unique(pd.concat([links.src, links.dst]).dropna().astype(str))).difference(hosts))
    ev = load_events(hosts)
    log(f"{len(hosts):,} hosts, {len(ev):,} bucketed remote-auth events")
    S, D = torch.as_tensor(ev.si.to_numpy()), torch.as_tensor(ev.ti.to_numpy())
    T = torch.as_tensor(ev.t.to_numpy())
    MSG = torch.as_tensor(np.log1p(ev.n.to_numpy()), dtype=torch.float32).unsqueeze(-1)
    n = len(hosts)
    m = TGN(n)
    opt = torch.optim.Adam(m.params, lr=1e-4 * 10)
    lossf = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(args.seed)
    (tra, trb) = SPLITS["train"]
    lo, hi = np.searchsorted(ev.t.to_numpy(), [(tra - 1) * 86400 + 1, trb * 86400 + 1])
    for ep in range(args.epochs):
        m.reset()
        m.train_mode(True)
        tot, nb = 0.0, 0
        for k in range(lo, hi, args.batch):
            sl = slice(k, min(k + args.batch, hi))
            s, d, t, msg = S[sl], D[sl], T[sl], MSG[sl]
            neg = torch.randint(0, n, (len(s),), generator=g)
            opt.zero_grad()
            # LastNeighborLoader numbers inserted events from 0 after reset -> index the train slice
            z = m.embed(torch.cat([s, d, neg]).unique(), T[lo:hi], MSG[lo:hi])
            pos, ng = m.logits(z, s, d), m.logits(z, s, neg)
            loss = lossf(pos, torch.ones_like(pos)) + lossf(ng, torch.zeros_like(ng))
            m.memory.update_state(s, d, t, msg)
            m.loader.insert(s, d)
            loss.backward()
            opt.step()
            m.memory.detach()
            tot, nb = tot + float(loss.detach()), nb + 1
            if nb % 1000 == 0:
                log(f"epoch {ep} batch {nb}: loss {tot / nb:.4f}")
        log(f"epoch {ep}: loss {tot / max(nb, 1):.4f}")
    # sequential scoring pass over days 1-58
    ch = links[(links.kind == "auth") & links.observed.astype(bool) & (links.src != links.dst)].copy()
    ch = ch.drop(columns="score").sort_values("t")
    ch["si"], ch["ti"] = hosts.get_indexer(ch.src.astype(str)), hosts.get_indexer(ch.dst.astype(str))
    cs, cd = torch.as_tensor(ch.si.to_numpy()), torch.as_tensor(ch.ti.to_numpy())
    ct = ch.t.to_numpy()
    ch_score = np.full(len(ch), np.nan)
    scores = np.empty(len(ev), np.float32)
    m.reset()
    m.train_mode(False)
    tt = ev.t.to_numpy()
    ci = 0
    with torch.no_grad():
        for k in range(0, len(ev), args.batch):
            sl = slice(k, min(k + args.batch, len(ev)))
            t_end = tt[sl.stop - 1]
            cj = np.searchsorted(ct, t_end, side="right")      # chain links up to the end of this batch
            s, d = S[sl], D[sl]
            qs, qd = torch.cat([s, cs[ci:cj]]), torch.cat([d, cd[ci:cj]])
            z = m.embed(torch.cat([qs, qd]).unique(), T, MSG)
            sc = -nn.functional.logsigmoid(m.logits(z, qs, qd)).numpy()
            scores[sl] = sc[:len(s)]
            ch_score[ci:cj] = sc[len(s):]
            ci = cj
            m.memory.update_state(s, d, T[sl], MSG[sl])
            m.loader.insert(s, d)
            if (k // args.batch) % 2000 == 0:
                log(f"scored {k:,} / {len(ev):,}")
    ch["score"] = ch_score
    pair = pd.DataFrame({"hr": ev.b.to_numpy(), "si": ev.si.to_numpy(), "ti": ev.ti.to_numpy(), "s": scores})
    res = {"seed": args.seed, "epochs": args.epochs, "n_hosts": n, "n_events": len(ev)}
    res["redteam_sanity"] = redteam_sanity(c, pair, hosts, BUCKET)
    log("red-team sanity check", res["redteam_sanity"])
    evaluate(c, pair, BUCKET, ch, links, hosts, res)
    res.pop("_per_chain").to_parquet(f"runs/tgn_seed{args.seed}_chains.parquet")
    Path(f"runs/tgn_seed{args.seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
