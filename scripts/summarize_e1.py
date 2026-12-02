"""Aggregate E1 results over seeds: mean +- std of every scalar metric (runs/e1_seed*.json)."""
import glob
import json

import numpy as np


def flat(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flat(v, key + ".")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield key, float(v)


runs = [json.load(open(f)) for f in sorted(glob.glob("runs/e1_seed[0-9].json"))]
vals = {}
for r in runs:
    for k, v in flat(r):
        vals.setdefault(k, []).append(v)
summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
           for k, v in vals.items() if not k.startswith(("ks_", "n_"))}
json.dump(summary, open("runs/e1_summary.json", "w"), indent=1)
for k, s in summary.items():
    if k.startswith(("artifact", "detectability", "sub_threshold", "observed")):
        print(f"{k:60s} {s['mean']:.3f} +- {s['std']:.3f} (n={s['n']})")
