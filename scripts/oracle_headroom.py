"""Oracle headroom: could ANY method separate chains from benign paths using point-detector evidence alone?

    PYTHONPATH=src python scripts/oracle_headroom.py --seed 0

The oracle knows each chain's links (perfect linkage across users/hosts) and sums per-link surprisal
-log(1 - pct), pct = percentile of the link's score among benign validation scores. Null: benign paths
with the same number of auth links whose percentiles are i.i.d. U(0,1) (independence makes the null
light-tailed, so this is optimistic for the oracle). Reports chain recall at path-level FPRs.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    L = pd.read_parquet(f"data/benchmark/seed={args.seed}/links.parquet")
    t = L[(L.split == "test") & ~L.is_decoy & (L.kind == "auth") & L.pct.notna()]
    s = lambda p: -np.log(np.clip(1 - p, 1e-7, 1))
    ch = t.assign(e=s(t.pct)).groupby("chain_id").agg(S=("e", "sum"), n=("e", "size"), fam=("familiar", "mean"))
    rng = np.random.default_rng(0)
    rows = []
    for n, g in ch.groupby("n"):
        null = s(rng.random((1_000_000, n))).sum(1)
        rows.append({"auth_links": n, "chains": len(g), **{
            f"recall@FPR{f:g}": round(float((g.S > np.quantile(null, 1 - f)).mean()), 3) for f in [1e-3, 1e-4, 1e-5]}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    for c in df.columns[2:]:
        print(c, round(float(np.average(df[c], weights=df.chains)), 3))
    print("median path evidence by familiar-link share:",
          ch.groupby(pd.cut(ch.fam, [-.01, .34, .67, 1.01]), observed=True).S.median().round(1).to_dict())


if __name__ == "__main__":
    main()
