"""E4 - where does chain detection succeed? Test-chain recall broken down by chain properties, over all seeds.

    PYTHONPATH=src python scripts/run_breakdown.py

Inputs: runs/pathglr_seed{S}_main_chains.parquet (Path-GLR and point/CUSUM configurations),
runs/euler_seed{S}_chains.parquet, runs/tgn_seed{S}_chains.parquet, data/benchmark/seed={S}/chains.jsonl.
Factors (full, non-decoy test chains):
  * template held out (never used for a train chain -> the evidence model never saw its techniques' order)
  * template window length (#steps), gap between steps (hours), familiar-edge probability
  * identity switch (more than one user in the chain), number of observed proc links
Budgets: equal false-alarm thresholds 10/day and 100/day. Reports recall and mean DPR of detected chains,
mean over seeds (+- std when >1 seed).
Output: runs/breakdown.json and docs/RESULTS_BREAKDOWN.md
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = {"path-GLR no branching cost (a=0)": "Path-GLR", "point(lam')": "point(lam')",
           "user-CUSUM(lam')": "user-CUSUM", "euler": "Euler", "tgn": "TGN"}
BUDGETS = ["10eq", "100eq"]


def chain_meta(seed: int) -> pd.DataFrame:
    rows = [json.loads(line) for line in open(f"data/benchmark/seed={seed}/chains.jsonl")]
    m = pd.DataFrame([{k: v for k, v in r.items() if k != "links"} for r in rows]).set_index("chain_id")
    links = pd.read_parquet(f"data/benchmark/seed={seed}/links.parquet")
    m["split"] = links.groupby("chain_id").split.first()
    obs = links[links.observed.astype(bool)]
    m["n_proc"] = obs[obs.kind == "proc"].groupby("chain_id").size().reindex(m.index).fillna(0)
    m["times"] = links.sort_values("t").groupby("chain_id").t.apply(np.array)
    train_tpl = set(m[m.split == "train"].template_id)
    m["held_out_template"] = ~m.template_id.isin(train_tpl)
    m["identity_switch"] = m.n_users > 1
    return m[(m.split == "test") & ~m.is_decoy.astype(bool)]


def detections(seed: int) -> pd.DataFrame:
    out = []
    f = Path(f"runs/pathglr_seed{seed}_main_chains.parquet")
    if f.exists():
        out.append(pd.read_parquet(f))
    for name in ["euler", "tgn"]:
        f = Path(f"runs/{name}_seed{seed}_chains.parquet")
        if f.exists():
            out.append(pd.read_parquet(f).assign(config=name))
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d = d[d.config.isin(METHODS)]
    d["method"] = d.config.map(METHODS)
    return d


def dpr(times, t):
    """Detection progress ratio: fraction of the chain's links that had occurred at detection."""
    return float(np.searchsorted(times, t, side="right") / len(times))


def main():
    seeds = sorted({int(re.search(r"seed(\d+)", f).group(1))
                    for f in glob.glob("runs/pathglr_seed*_main_chains.parquet") + glob.glob("runs/euler_seed*_chains.parquet")})
    recs = []
    for s in seeds:
        meta, det = chain_meta(s), detections(s)
        if det.empty:
            continue
        for (method), g in det.groupby("method"):
            g = g.set_index("chain_id").reindex(meta.index)
            for B in BUDGETS:
                t = g[f"t_detect@{B}"]
                df = meta.assign(hit=t.notna(), dpr=[dpr(tm, x) if pd.notna(x) else np.nan
                                                      for tm, x in zip(meta.times, t)])
                df["length"] = df.template_window
                df["gap_h"] = df.gap_hours
                df["familiar"] = df.familiar_prob
                df["proc_links"] = np.minimum(df.n_proc, 3).astype(int).astype(str).replace({"3": "3+"})
                recs.append(df.assign(seed=s, method=method, budget=B)[
                    ["seed", "method", "budget", "hit", "dpr", "held_out_template", "length", "gap_h",
                     "familiar", "identity_switch", "proc_links"]])
    R = pd.concat(recs, ignore_index=True)
    factors = ["held_out_template", "length", "gap_h", "familiar", "identity_switch", "proc_links"]
    out, md = {"seeds": seeds}, [f"# E4 breakdown (test full chains; seeds {seeds}; equal-FA budgets)\n"]
    order = [m for m in ["Path-GLR", "point(lam')", "user-CUSUM", "Euler", "TGN"] if m in set(R.method)]
    for B in BUDGETS:
        for fac in factors:
            per_seed = R[R.budget == B].groupby(["method", fac, "seed"]).agg(rec=("hit", "mean"), n=("hit", "size"))
            agg = per_seed.groupby(["method", fac]).agg(mean=("rec", "mean"), std=("rec", "std"), n=("n", "sum"))
            out[f"{B}/{fac}"] = {f"{m}|{v}": {"recall": round(r["mean"], 4), "std": round(float(np.nan_to_num(r["std"])), 4),
                                              "n": int(r["n"])} for (m, v), r in agg.iterrows()}
            tab = agg["mean"].unstack(0)[order]
            sd = agg["std"].unstack(0)[order]
            n = agg["n"].unstack(0)[order[0]]
            md.append(f"\n## {fac} @ {B.replace('eq', '')}/day\n\n| {fac} | n | " + " | ".join(order) + " |\n|"
                      + "---|" * (len(order) + 2) + "\n")
            for v in tab.index:
                cells = [f"{100 * tab.loc[v, m]:.1f}%" + (f" ±{100 * sd.loc[v, m]:.1f}" if len(seeds) > 1 and pd.notna(sd.loc[v, m]) else "")
                         for m in order]
                md.append(f"| {v} | {int(n.loc[v])} | " + " | ".join(cells) + " |\n")
    Path("runs/breakdown.json").write_text(json.dumps(out, indent=1, default=str))
    Path("docs/RESULTS_BREAKDOWN.md").write_text("".join(md))
    print("".join(md))


if __name__ == "__main__":
    main()
