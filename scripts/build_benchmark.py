"""Build the injected-chain benchmark for one seed over LANL days 1-58 (split option 1).

    PYTHONPATH=src python scripts/build_benchmark.py --seed 0

Windows (configs/data.yaml): test = 8-30 (redteam period), train = 31-54, val = 55-58; days 1-7 warm-up.
  * test chains use all core templates (incl. held-out ones); train/val chains never use held-out templates
  * users and foothold hosts of test chains are excluded from train/val chains (entity separation; shared
    servers are not excluded - see the comment in main)
  * every split gets decoys (partial chains that never complete) as hard negatives
  * all chains are injected into ONE auth stream, re-scored by the point detector (history-only), and each
    link's realized signal is stored as a percentile of benign validation scores of the clean stream

Outputs in data/benchmark/seed=S/: chains.jsonl, injected_{auth,proc,flow}.parquet, links.parquet,
scores/day=XX.parquet (point-detector scores of the injected stream = model input), config.yaml.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from chainid.benchmark import Context, generate, save, write_injected
from chainid.injector import Template
from chainid.point_detector import RarityDetector

LANL = Path("data/processed/lanl")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split_parity(chains) -> pd.DataFrame:
    """Per-split composition of auth links; train/val should match test (no split artifact to learn)."""
    a = pd.DataFrame([{**l, "split": c["split"]} for c in chains if not c["is_decoy"] for l in c["links"]
                      if l["kind"] == "auth"])
    return a.assign(self_link=a.src == a.dst).groupby("split")[["familiar", "self_link"]].mean().round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/benchmark")
    ap.add_argument("--dry-run", action="store_true",
                    help="generate chains only and print per-split link composition (split-parity check)")
    ap.add_argument("--keep-auth", action="store_true", help="keep the injected auth stream copy (~5 GB)")
    args = ap.parse_args()
    data_cfg = yaml.safe_load(open("configs/data.yaml"))["lanl"]
    grid = yaml.safe_load(open("configs/injection_grid.yaml"))
    sp = {k: tuple(v) for k, v in data_cfg["split_days"].items()}
    excl_hosts = set(data_cfg["exclude_foothold_hosts"])
    lib = yaml.safe_load(open("templates/library.yaml"))
    core = {t: Template.load(f"templates/{t}.yaml") for t in lib["core"]}
    seen = [core[t] for t in lib["core"] if t not in lib["held_out_test_only"]]
    out = Path(args.out) / f"seed={args.seed}"
    g = grid["benchmark"]

    all_chains, all_rows = [], {"auth": [], "proc": [], "flow": []}
    used_users, used_hosts = set(), set()
    plan = [("test", list(core.values()), (1, sp["warmup"][1])),
            ("train", seen, (1, sp["test"][1])),
            ("val", seen, (1, sp["test"][1]))]
    for i, (split, templates, hist) in enumerate(plan):
        log(f"[{split}] building context: history days {hist}, donor/window days {sp[split]}")
        ctx = Context.build(LANL, hist, sp[split], sorted(excl_hosts), seed=args.seed)
        chains, rows = generate(ctx, templates, g["n_chains"][split], sp[split], g["lengths"], g["gaps_h"],
                                g["familiar_probs"], seed=args.seed * 10 + i,
                                exclude_hosts=excl_hosts | (used_hosts if split != "test" else set()),
                                exclude_users=frozenset(used_users if split != "test" else ()),
                                decoy_ratio=g["decoy_ratio"], split=split,
                                observed_kinds=tuple(g["observed_kinds"]),
                                max_chains_per_user=g.get("max_chains_per_user"))
        if split == "test":   # entity separation: test entities never appear in train/val chains
            used_users = {l["user"] for c in chains for l in c["links"]}
            # only foothold workstations (a chain's starting host) are separated: excluding every destination
            # would remove the shared servers (DCs, file servers) that almost all users touch and leave train/val
            # with rare destinations only - a split artifact (seed 0: median dst had 8 users vs 27.7k in test)
            # a user's most frequent source host is often itself a shared server, so only workstation-like
            # footholds (<= 10 distinct users in history) are separated
            used_hosts = {h for h in (c["links"][0]["src"] for c in chains)
                          if len(ctx.host_users.get(h, ())) <= 10}
        n_dec = sum(c["is_decoy"] for c in chains)
        if split == "test":
            log(f"[test] separated: {len(used_users)} users, {len(used_hosts)} foothold workstations")
        log(f"[{split}] {len(chains) - n_dec} chains + {n_dec} decoys; lengths "
            f"{pd.Series([c['length'] for c in chains if not c['is_decoy']]).value_counts().sort_index().to_dict()}")
        all_chains += chains
        for k in all_rows:
            if len(rows[k]):
                all_rows[k].append(rows[k])
        del ctx, rows                    # free the window's context before building the next one
        gc.collect()
    rows = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in all_rows.items()}
    parity = split_parity(all_chains)
    log("split parity (full chains, auth links):\n" + parity.to_string())
    if args.dry_run:
        return
    save(out, all_chains, rows, {"seed": args.seed, "splits": data_cfg["split_days"], "grid": g,
                                 "templates_core": lib["core"], "held_out": lib["held_out_test_only"]})

    log("writing injected auth stream and re-scoring days 1-58")
    write_injected(LANL, out, rows["auth"], max_day=58)
    RarityDetector(out / "auth", out / "scores").run(1, 58, log=lambda r: None)
    if not args.keep_auth:
        shutil.rmtree(out / "auth")

    log("measuring realized link signal")
    con = duckdb.connect()
    con.execute("set enable_progress_bar=false")
    a, b = sp["val"]
    ref = np.sort(con.execute(f"""select score from read_parquet([{', '.join(f"'{LANL}/scores/day={d:02d}.parquet'" for d in range(a, b + 1))}])""").fetchnumpy()["score"])
    tau = json.load(open("runs/point_detector.json"))["tau"]
    con.register("inj", rows["auth"][["time", "src_user", "src_host", "dst_host", "chain_id"]])
    sc = con.execute(f"""select s.time, s.src_user, s.src_host, s.dst_host, s.score, inj.chain_id
        from read_parquet('{out}/scores/*.parquet') s join inj using (time, src_user, src_host, dst_host)""").df()
    sc = sc.drop_duplicates(["time", "src_user", "src_host", "dst_host"])
    links = pd.DataFrame([{**l, "chain_id": c["chain_id"], "split": c["split"], "is_decoy": c["is_decoy"]}
                          for c in all_chains for l in c["links"]])
    links = links.merge(sc.rename(columns={"time": "t", "src_user": "user", "src_host": "src", "dst_host": "dst"}),
                        on=["chain_id", "t", "user", "src", "dst"], how="left")
    links["pct"] = np.where(links.score.notna(), np.searchsorted(ref, links.score.fillna(0).to_numpy()) / len(ref), np.nan)
    for k, t in tau.items():
        links[f"below_{k}"] = links.score.isna() | (links.score < t)
    links.drop(columns=["source"]).to_parquet(out / "links.parquet", index=False)

    full = links[~links.is_decoy]
    summary = {
        "seed": args.seed,
        "chains": {f"{s}/{'decoy' if d else 'full'}": int(n) for (s, d), n in
                   pd.DataFrame(all_chains).groupby(["split", "is_decoy"]).size().items()},
        "auth_links_scored": int(links.score.notna().sum()),
        "auth_links_total": int((links.kind == "auth").sum()),
        "observed_fraction_by_kind": links.groupby("kind")["observed"].mean().round(3).to_dict(),
        "chains_all_links_below_100_per_day_by_split": full.groupby("split").apply(
            lambda d: d.groupby("chain_id")["below_100_alerts_per_day"].all().mean()).round(3).to_dict(),
        "max_link_pct_median_by_split": full.groupby(["split", "chain_id"]).pct.max().groupby("split").median().round(4).to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
