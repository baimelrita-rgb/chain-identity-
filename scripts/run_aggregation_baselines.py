"""Go/no-go experiment: do SIMPLE evidence-aggregation baselines already catch the injected chains?

    PYTHONPATH=src python scripts/run_aggregation_baselines.py --seed 0

Each baseline keeps, per entity (user / source host / destination host), an accumulator over the
point-detector scores of that entity's events. Only events whose score exceeds a floor k contribute
x = score - k (k = benign percentile), so the accumulators only need the top few % of events:
  * wsum_W   : sum of x over the last W (W = 1 s -> the point detector itself, 1 d, 7 d, 21 d)
  * count_W  : number of events with score > k in the last W
  * decay_H  : exponentially decayed sum of x, half-life H (time-based CUSUM-like accumulator)
Alerting unit = entity-day: an entity alerts on a day if its accumulator crosses h at any event that
day. h is calibrated on the CLEAN stream, validation days (55-58), for a budget of B alerting
entity-days per day; the realized benign rate on the clean test period (8-30) is also reported.
A chain is detected at the first link (u, t) whose entity's accumulator at t is >= h while the same
entity WITHOUT the chain (clean stream) is still < h - i.e. the alert is attributable to the chain;
DPR = index of that link / chain length.

Protocol (--protocol):
  * isolated (default): accumulator = clean-stream value + contributions of THIS chain's own links only,
    i.e. every chain is evaluated as if it were the only intrusion. Needed because the benchmark injects
    thousands of chains into one stream and ~70% of test links hit the same 10 central servers, so in the
    shared stream an entity's accumulator is filled by OTHER chains (seed 0: dst-host wsum reached 91%
    recall at 10/day in the shared stream).
  * shared: accumulator over the injected stream (all chains together) - reported for comparison only.

The best configuration per budget is selected ON TEST -> an optimistic upper bound for these baselines
(conservative for the paper's claim). Output: runs/agg_baselines_seed{S}_{protocol}.{json,csv}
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

from chainid.metrics import ChainResult, summarize

DAY = 86400
SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
BUDGETS = [10, 100, 1000]                     # alerting entity-days per day
ENT_COL = {"user": "src_user", "src": "src_host", "dst": "dst_host"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_high(scores: Path, kmin: float) -> pd.DataFrame:
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    df = c.execute(f"""select time, src_user, src_host, dst_host, score::float score
                       from read_parquet('{scores}/*.parquet') where score > {kmin}""").df()
    return df


class Acc:
    """Per-entity sorted event series with vectorized accumulator queries."""

    K = 10 ** 8                                # > max time (58 days ~ 5e6 s)

    def __init__(self, ent: pd.Series, t: np.ndarray, x: np.ndarray, codes: dict):
        e = ent.map(codes).to_numpy()
        o = np.lexsort((t, e))
        self.e, self.t, self.x = e[o], t[o].astype(np.int64), x[o]
        self.key = self.e.astype(np.int64) * self.K + self.t
        self.start = np.r_[0, np.flatnonzero(np.diff(self.e)) + 1]
        self.gstart = np.repeat(self.start, np.diff(np.r_[self.start, len(self.e)]))   # group start per row
        grp = pd.Series(self.e)
        self.cs_x = pd.Series(self.x).groupby(grp.values).cumsum().to_numpy()
        self.cs_n = np.arange(len(self.e)) - self.gstart + 1
        self._decay = {}
        self._grp = grp.values

    def decay_series(self, half_life: float) -> np.ndarray:
        """D_i = sum_{j<=i, same entity} x_j * exp(-(t_i - t_j) * ln2 / H), via per-entity cumsum."""
        if half_life not in self._decay:
            lam = np.log(2) / half_life
            # shift times per entity to keep exponents small (entity's first event at 0)
            t0 = self.t[self.gstart]
            w = self.x * np.exp(lam * (self.t - t0))
            cs = pd.Series(w).groupby(self._grp).cumsum().to_numpy()
            self._decay[half_life] = cs * np.exp(-lam * (self.t - t0))
        return self._decay[half_life]

    def last_idx(self, e: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Index of the entity's last event at or before t (-1 if none)."""
        i = np.searchsorted(self.key, e.astype(np.int64) * self.K + t, side="right") - 1
        ok = (i >= 0) & (self.e[np.clip(i, 0, None)] == e)
        return np.where(ok, i, -1)

    def query(self, stat: str, p: float, e: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Accumulator value of entity e at time t (inclusive)."""
        i = self.last_idx(e, t)
        out = np.zeros(len(e))
        m = i >= 0
        if not m.any():
            return out
        ii, ee, tt = i[m], e[m], t[m]
        if stat == "decay":
            out[m] = self.decay_series(p)[ii] * np.exp(-np.log(2) / p * (tt - self.t[ii]))
            return out
        cs = self.cs_x if stat == "wsum" else self.cs_n
        j = self.last_idx(ee, tt - p)
        out[m] = cs[ii] - np.where(j >= 0, cs[np.clip(j, 0, None)], 0)
        return out

    def at_events(self, stat: str, p: float) -> np.ndarray:
        """Accumulator value right after each event (its own time)."""
        return self.query(stat, p, self.e, self.t)


def chain_pairs(links: pd.DataFrame) -> pd.DataFrame:
    """All (query link i, earlier-or-same link j) pairs within a chain."""
    # raw auth scores only (proc links carry proc-detector scores on a different scale)
    l = links[["chain_id", "t", "user", "src", "dst"]].assign(
        score=links.score.where(links.kind == "auth"), i=np.arange(len(links)))
    m = l.merge(l, on="chain_id", suffixes=("", "_j"))
    return m[m.t_j <= m.t]


def own_contribution(pairs, ent, stat, p, k, n) -> np.ndarray:
    """Accumulator contribution of each link's own chain (links j <= i on the same entity)."""
    m = pairs[(pairs[ent] == pairs[f"{ent}_j"]) & (pairs.score_j > k)]
    dt = (m.t - m.t_j).to_numpy()
    x = (m.score_j - k).to_numpy()
    if stat == "decay":
        v = x * np.exp(-np.log(2) / p * dt)
    else:
        v = np.where(dt < p, x if stat == "wsum" else 1.0, 0.0)
    return np.bincount(m.i.to_numpy(), weights=v, minlength=n)


def configs():
    for p in [1, DAY, 7 * DAY, 21 * DAY]:
        yield "wsum", p
    for p in [DAY, 7 * DAY, 21 * DAY]:
        yield "count", p
    for p in [DAY, 7 * DAY]:
        yield "decay", p


def name(stat, p):
    return f"{stat}_{'1s' if p == 1 else f'{p // DAY}d'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", default="data/processed/lanl/scores")
    ap.add_argument("--protocol", choices=["isolated", "shared"], default="isolated")
    ap.add_argument("--floors", default="0.95,0.99,0.999", help="benign percentiles used as floor k")
    args = ap.parse_args()
    bench = Path(f"data/benchmark/seed={args.seed}")
    pct = json.load(open("runs/point_detector.json"))["benign_score_percentiles"]
    floors = {q: pct[q] for q in args.floors.split(",")}
    kmin = min(floors.values())
    log(f"loading events with score > {kmin:.2f}")
    clean, inj = load_high(Path(args.clean), kmin), load_high(bench / "scores", kmin)
    log(f"clean {len(clean):,} / injected {len(inj):,} high-score events")
    links = pd.read_parquet(bench / "links.parquet").sort_values(["chain_id", "t"])
    chains = links.groupby("chain_id").agg(split=("split", "first"), is_decoy=("is_decoy", "first"),
                                           length=("t", "size")).reset_index()
    (va, vb), (ta, tb) = SPLITS["val"], SPLITS["test"]
    links = links.reset_index(drop=True)
    pairs = chain_pairs(links)
    groups = {}                                        # (split, is_decoy) -> {chain_id: sorted link times}
    for sp in ["test", "val"]:
        for dec in [False, True]:
            ids = chains[(chains.split == sp) & (chains.is_decoy == dec)].chain_id
            groups[sp, dec] = links[links.chain_id.isin(ids)].groupby("chain_id").t.apply(list).to_dict()
    results, rows = {}, []
    for ent, col in ENT_COL.items():
        codes = {v: i for i, v in enumerate(pd.unique(pd.concat([clean[col], inj[col], links[ent]])))}
        le = links[ent].map(codes).to_numpy()
        lt = links.t.to_numpy(np.int64)
        for q, k in floors.items():
            cm, im = clean.score > k, inj.score > k
            A_c = Acc(clean.loc[cm, col], clean.time[cm].to_numpy(), (clean.score[cm] - k).to_numpy(), codes)
            A_i = Acc(inj.loc[im, col], inj.time[im].to_numpy(), (inj.score[im] - k).to_numpy(), codes)
            day_c = (A_c.t - 1) // DAY + 1
            for stat, p in configs():
                if stat != "wsum" and p == 1:
                    continue
                s_c = A_c.at_events(stat, p)
                ed = pd.DataFrame({"e": A_c.e, "d": day_c, "s": s_c}).groupby(["e", "d"]).s.max().reset_index()
                val_max = np.sort(ed.s[(ed.d >= va) & (ed.d <= vb)].to_numpy())[::-1]
                test_ed = ed[(ed.d >= ta) & (ed.d <= tb)]
                base = A_c.query(stat, p, le, lt)          # the entity without this chain (clean stream)
                if args.protocol == "shared":
                    s_l = A_i.query(stat, p, le, lt)
                else:
                    s_l = base + own_contribution(pairs, ent, stat, p, k, len(links))
                for B in BUDGETS:
                    n = B * (vb - va + 1)
                    h = val_max[n - 1] if len(val_max) >= n else 0.0
                    h = max(h, 1e-9)
                    fp_test = float((test_ed.s >= h).sum() / (tb - ta + 1))
                    # attributable detection only: the chain must push the entity over h; an entity that is
                    # already alerting on benign traffic alone (seed 0: 11 central servers alert every test
                    # day and receive 51% of chain links) gives no credit
                    hit = links.assign(hit=(s_l >= h) & (base < h))
                    first = hit[hit.hit].groupby("chain_id").t.min()
                    rec = {}
                    for (sp, dec), lt_by in groups.items():
                        sm = summarize([ChainResult(c, ts, first.get(c)) for c, ts in lt_by.items()])
                        rec[f"{sp}{'_decoy' if dec else ''}"] = {k2: round(v, 4) for k2, v in sm.items()
                                                                 if k2 != "n_chains"}
                    rows.append({"entity": ent, "floor": q, "config": name(stat, p), "budget": B,
                                 "h": float(h), "fp_per_day_test_clean": round(fp_test, 1), **{
                                     f"{s}.{m}": v for s, d in rec.items() for m, v in d.items()}})
                log(f"{ent:4s} k=p{q:<6s} {name(stat, p):9s} test recall@B=10/100/1000: "
                    + " / ".join(f"{r['test.chain_recall']:.3f}" for r in rows[-3:]))
    df = pd.DataFrame(rows)
    out = Path(f"runs/agg_baselines_seed{args.seed}_{args.protocol}.json")
    best = {}
    for B in BUDGETS:
        d = df[df.budget == B].sort_values("test.chain_recall", ascending=False)
        best[B] = d.head(5).to_dict("records")
        point = df[(df.budget == B) & (df.config == "wsum_1s") & (df.entity == "user")]
        best[f"point_{B}"] = point.sort_values("test.chain_recall", ascending=False).head(1).to_dict("records")
    out.write_text(json.dumps({"rows": rows, "best_on_test": best}, indent=1, default=float))
    df.to_csv(out.with_suffix(".csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["entity", "floor", "config", "budget", "fp_per_day_test_clean", "test.chain_recall",
            "test.mean_dpr_detected", "test.recall@50%", "test_decoy.chain_recall", "val.chain_recall"]
    for B in BUDGETS:
        print(f"\n=== budget {B} entity-days/day: top 5 configs (selected on test) ===")
        print(df[df.budget == B].sort_values("test.chain_recall", ascending=False)[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
