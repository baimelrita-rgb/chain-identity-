"""Aggregate Path-GLR / baseline / triage results over seeds: mean and 95% t-interval.

    python scripts/summarize_seeds.py

Inputs: runs/pathglr_seed{S}_main.json (rows + union), runs/euler_seed{S}.json, runs/tgn_seed{S}.json,
runs/triage_seed{S}.json, runs/proc_realism_seed{S}.json. Output: runs/seeds_summary.json, docs/RESULTS_SEEDS.md
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

B = [10, 100, 1000]


def ci(xs):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if len(xs) == 0:
        return None
    m = xs.mean()
    h = stats.t.ppf(0.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return {"mean": round(float(m), 4), "ci95": round(float(h), 4), "n": len(xs)}


def fmt(c, pct=True):
    if c is None:
        return "--"
    k, d = (100, 1) if pct else (1, 3)
    return f"{k * c['mean']:.{d}f} ± {k * c['ci95']:.{d}f}" if c["n"] > 1 else f"{k * c['mean']:.{d}f}"


def seed_of(f):
    return int(re.search(r"seed(\d+)", f).group(1))


def main():
    rows = {}
    for f in glob.glob("runs/pathglr_seed*_main.json"):
        d = json.load(open(f))
        for r in d["rows"] + d.get("union", []):
            rows.setdefault(r["config"], {})[seed_of(f)] = r
    for name in ["euler", "tgn"]:
        for f in glob.glob(f"runs/{name}_seed[0-9].json"):
            rows.setdefault(name.capitalize() if name == "euler" else "TGN", {})[seed_of(f)] = json.load(open(f))
    keys = ([f"test.recall@{b}eq" for b in B] + ["test.dpr@100eq", "test.recall50@100eq", "test_decoy.recall@100eq"]
            + [f"redteam.userday_recall@{b}eq" for b in B] + [f"test.recall@{b}" for b in B])
    out = {cfg: {k: ci([r.get(k) for r in by.values()]) for k in keys} | {"seeds": sorted(by)}
           for cfg, by in rows.items()}
    tri = {}
    for f in glob.glob("runs/triage_seed*.json"):
        for r in json.load(open(f))["rows"]:
            if r["calibration"] == "eq":
                tri.setdefault((r["B"], r["K"], r["stage2"]), {})[seed_of(f)] = r
    out["_triage"] = {f"B={b}|K={k}|{s}": {m: ci([r.get(m) for r in by.values()])
                                           for m in ["test.recall", "test_noisy.recall", "test_quiet.recall", "test_decoy.recall"]}
                      | {"seeds": sorted(by)} for (b, k, s), by in tri.items()}
    real = {}
    for f in glob.glob("runs/proc_realism_seed*.json"):
        d = json.load(open(f))
        real[seed_of(f)] = d
    out["_proc_realism"] = {k: ci([d.get(k) for d in real.values()])
                            for k in ["artifact_auc", "artifact_auc_score_matched", "signal_auc"]}
    out["_proc_realism"]["user_stratified_artifact_auc"] = ci(
        [d.get("user_stratified", {}).get("artifact_auc") for d in real.values()])
    Path("runs/seeds_summary.json").write_text(json.dumps(out, indent=1))

    order = ["Euler", "TGN", "point(lam raw)", "point(lam')", "user-CUSUM(lam')", "path-GLR no branching cost (a=0)",
             "path-GLR a=0 L=4", "union[point(lam raw) + path-GLR no branching cost (a=0)]"]
    md = ["# Results over seeds (mean ± 95% CI; equal false alarms)\n\n",
          "| method | seeds | @10 | @100 | @1000 | DPR@100 | R@50%@100 | decoy@100 | red-team user-days @10/100/1000 |\n",
          "|---|---|---|---|---|---|---|---|---|\n"]
    for cfg in order:
        if cfg not in out:
            continue
        o = out[cfg]
        red = " / ".join(fmt(o[f"redteam.userday_recall@{b}eq"]) for b in B)
        md.append(f"| {cfg} | {o['seeds']} | " + " | ".join(fmt(o[f"test.recall@{b}eq"]) for b in B)
                  + f" | {fmt(o['test.dpr@100eq'], False)} | {fmt(o['test.recall50@100eq'])} | "
                  + f"{fmt(o['test_decoy.recall@100eq'])} | {red} |\n")
    md.append("\n## Post-alert triage (equal FA; test recall, noisy / quiet chains)\n\n| B | K | stage 2 | seeds | all | noisy | quiet | decoy |\n|---|---|---|---|---|---|---|---|\n")
    for k in sorted(out["_triage"], key=lambda s: (int(s.split("|")[0][2:]), int(s.split("|")[1][2:]), s)):
        o = out["_triage"][k]
        b, kk, s = k.split("|")
        md.append(f"| {b[2:]} | {kk[2:]} | {s} | {o['seeds']} | {fmt(o['test.recall'])} | {fmt(o['test_noisy.recall'])} | "
                  f"{fmt(o['test_quiet.recall'])} | {fmt(o['test_decoy.recall'])} |\n")
    pr = out["_proc_realism"]
    md.append("\n## Proc realism (AUC)\n\n" + "".join(f"- {k}: {fmt(v, False) if v else '--'}\n" for k, v in pr.items()))
    Path("docs/RESULTS_SEEDS.md").write_text("".join(md))
    print("".join(md))


if __name__ == "__main__":
    main()
