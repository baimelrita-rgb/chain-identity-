"""Post-alert triage on top of Path-GLR: can a second stage cut false positives at a fixed analyst budget?

    PYTHONPATH=src python scripts/run_triage.py --seed 0

Two-stage pipeline. Stage 1 = Path-GLR (main configuration) run at a looser threshold that produces K*B
alerting user-days per day. Stage 2 re-ranks each stage-1 alert (the first crossing of a user-day) with
features available at alert time, and passes only enough of them that B benign alerts per day reach the
analyst. K = 1 is plain Path-GLR at budget B.

Stage-2 scorers
  * rule "novelty": alerts of users/hosts that already alerted in the previous 28 days go to the back of
    the queue (lexicographic: fewer recurrences first, then W).
  * learned triage (GBDT): alert-time features
      - the alert itself: W, lam' of the crossing event, best path length, identity switch, remote (a != b)
      - recurrence ("similar historical alerts"): prior alert days in the last 28 days of the user, of the
        src host, of the dst host and of the (user, dst host) edge
      - the user's own history of path scores: median and max of the user's daily max W over the last 28
        days, and W minus that median
    trained on TRAIN-split chain alerts (positives) vs clean alerts of the train days 31-54 (negatives).
All history features use only clean-stream alerts of earlier days, so they are causal and the chain never
influences its own features.

Thresholds: stage 1 and stage 2 are calibrated on the validation days (deployable), and separately on the
clean test days (equal false-alarm control: exactly B benign alerts reach the analyst per test day).

Caveat: the evidence model lam was trained on train-split chain links, so stage-2 positives carry slightly
optimistic lam values; the triage model is evaluated on test chains only.

Output: runs/triage_seed{S}.json / .csv
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from chainid.metrics import ChainResult, summarize
from chainid.pathglr import NEVER, PATH
from run_pathglr import SPLITS, Vocab, chain_events, log, run_pass

BUDGETS = [10, 100]
KS = [1, 3, 10]
HIST = 28
FEATS = ["W", "lam", "hop", "switch", "remote", "r_user", "r_src", "r_dst", "r_edge",
         "u_med", "u_max", "W_minus_med"]


def history_tables(first_alert, fa_ab, umax, j, n_days=60):
    """Per-day clean alert sets at threshold j -> causal recurrence lookups."""
    alerted = first_alert[:, :, j] < NEVER
    host_days, edge_days = {}, {}
    us, ds = np.nonzero(alerted)
    for u, d in zip(us, ds):
        a, b = fa_ab[u, d, j]
        for h in {int(a), int(b)}:
            host_days.setdefault(h, []).append(d)
        edge_days.setdefault((int(u), int(b)), []).append(d)
    host_days = {k: np.unique(v) for k, v in host_days.items()}
    edge_days = {k: np.unique(v) for k, v in edge_days.items()}
    cum_user = np.cumsum(alerted, axis=1)                     # alerts of user up to and including day d
    um = np.where(np.isfinite(umax), umax, 0.0)
    return alerted, cum_user, host_days, edge_days, um


def recur(days_sorted, d):
    if days_sorted is None:
        return 0
    return int(np.searchsorted(days_sorted, d) - np.searchsorted(days_sorted, d - HIST))


def featurize(rows, tabs):
    alerted, cum_user, host_days, edge_days, um = tabs
    out = []
    for u, d, a, b in zip(rows.u, rows.d, rows.a, rows.b):
        lo = max(d - HIST, 0)
        r_user = int(cum_user[u, d - 1] - (cum_user[u, lo - 1] if lo > 0 else 0)) if d > 0 else 0
        hist = um[u, lo:d]
        out.append((r_user, recur(host_days.get(int(a)), d), recur(host_days.get(int(b)), d),
                    recur(edge_days.get((int(u), int(b))), d),
                    float(np.median(hist)) if len(hist) else 0.0, float(hist.max()) if len(hist) else 0.0))
    f = pd.DataFrame(out, columns=["r_user", "r_src", "r_dst", "r_edge", "u_med", "u_max"], index=rows.index)
    rows = pd.concat([rows, f], axis=1)
    rows["remote"] = (rows.a != rows.b).astype(float)
    rows["W_minus_med"] = rows.W - rows.u_med
    return rows


def clean_alerts(e, j, lo, hi):
    fa = e.first_alert[:, lo:hi + 1, j]
    us, dd = np.nonzero(fa < NEVER)
    d = dd + lo
    f = e.fa_feat[us, d, j]
    ab = e.fa_ab[us, d, j]
    return pd.DataFrame({"u": us, "d": d, "a": ab[:, 0], "b": ab[:, 1], "W": f[:, 0], "lam": f[:, 1],
                         "hop": f[:, 2], "switch": f[:, 3], "y": 0})


def chain_alerts(e, j, h, cev):
    """Per (chain, day): the chain's first attributable crossing (the alert of that user-day)."""
    W = e.out_W[:len(cev)]
    fa = e.first_alert[cev.u.to_numpy(), cev.day.to_numpy(), j]
    hit = (W >= h) & (fa > cev.t.to_numpy())
    c = cev[hit].assign(W=W[hit], lam=e.out_lam[:len(cev)][hit], hop=e.out_hop[:len(cev)][hit],
                        switch=(cev.du[hit] >= 0).astype(float))
    c = c.sort_values("t").groupby(["chain_id", "day"]).head(1)
    return pd.DataFrame({"chain_id": c.chain_id, "t": c.t, "u": c.u, "d": c.day, "a": c.a, "b": c.b,
                         "W": c.W, "lam": c.lam, "hop": c.hop.astype(float), "switch": c.switch, "y": 1})


def budget_threshold(scores, n_days, B):
    s = np.sort(scores)[::-1]
    k = B * n_days
    return float(s[k - 1]) if k <= len(s) else -np.inf


def chain_noise(cev, tabs):
    """Stress-test strata: does the chain touch an entity (user, src or dst host) that alerted on the clean
    stream in the 28 days before the chain started? Such chains 'hide in the noise' that triage suppresses."""
    alerted, cum_user, host_days, _, _ = tabs
    start = cev.groupby("chain_id").day.min()
    out = {}
    for cid, g in cev.groupby("chain_id"):
        d = int(start[cid])
        lo = max(d - HIST, 0)
        noisy = any(cum_user[u, d - 1] - (cum_user[u, lo - 1] if lo > 0 else 0) > 0 for u in set(g.u)) if d > 0 else False
        noisy = noisy or any(recur(host_days.get(int(h)), d) > 0 for h in set(g.a) | set(g.b))
        out[cid] = noisy
    return pd.Series(out)


def recall_table(ca, passed, links, noisy=None):
    link_times = links.sort_values("t").groupby("chain_id").t.apply(list).to_dict()
    meta = links.groupby("chain_id")[["split", "is_decoy"]].first()
    first = ca[passed].groupby("chain_id").t.min()
    res = {}
    for (sp, dec), g in meta.groupby(["split", "is_decoy"]):
        if sp != "test":
            continue
        groups = {"": g.index}
        if noisy is not None and not dec:
            nz = noisy.reindex(g.index).fillna(False).astype(bool)
            groups.update({"_noisy": g.index[nz.to_numpy()], "_quiet": g.index[~nz.to_numpy()]})
            res["test.frac_noisy"] = round(float(nz.mean()), 4)
        for sfx, ids in groups.items():
            sm = summarize([ChainResult(c, link_times[c], first.get(c)) for c in ids])
            tag = f"{sp}{'_decoy' if dec else ''}{sfx}"
            res[f"{tag}.recall"] = round(sm["chain_recall"], 4)
            if sfx == "":
                res[f"{tag}.dpr"] = round(sm["mean_dpr_detected"], 4)
                res[f"{tag}.recall50"] = round(sm["recall@50%"], 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    links = pd.read_parquet(f"data/benchmark/seed={args.seed}/links.parquet")
    em = pickle.load(open(f"runs/evidence_seed{args.seed}.pkl", "rb"))
    cache = Path(f"data/pathglr/seed={args.seed}")
    vocab = Vocab(links)
    chain_idx = {c: i for i, c in enumerate(links.chain_id.unique())}
    cev = chain_events(links, vocab, em)
    split_of = links.groupby("chain_id").split.first()
    cfg = {"mode": PATH, "alpha": 0.0, "beta": float(np.log(3))}
    n_nodes = vocab.nu + len(vocab.hosts)
    (tra, trb), (va, vb), (ta, tb) = SPLITS["train"], SPLITS["val"], SPLITS["test"]

    e1 = run_pass(cache, cfg, [], n_nodes, vocab.nu, len(chain_idx), len(cev))

    def thr(lo, hi, n):
        vm = e1.umax[:, lo:hi + 1].ravel()
        vm = np.sort(vm[np.isfinite(vm)])[::-1]
        return float(vm[n * (hi - lo + 1) - 1])

    combos = [(B, K, cal) for B in BUDGETS for K in KS for cal in ("val", "eq")]
    hs = [thr(va, vb, B * K) if cal == "val" else thr(ta, tb, B * K) for B, K, cal in combos]
    log("stage-1 thresholds", dict(zip([f"{B}x{K}/{c}" for B, K, c in combos], np.round(hs, 2))))
    e2 = run_pass(cache, cfg, hs, n_nodes, vocab.nu, len(chain_idx), len(cev))

    rows, desc = [], {}
    for j, ((B, K, cal), h) in enumerate(zip(combos, hs)):
        tabs = history_tables(e2.first_alert, e2.fa_ab, e1.umax, j)
        ca = featurize(chain_alerts(e2, j, h, cev), tabs)
        ca["split"] = ca.chain_id.map(split_of)
        noisy = chain_noise(cev[cev.chain_id.map(split_of) == "test"], tabs)
        cl = {nm: featurize(clean_alerts(e2, j, lo, hi), tabs)
              for nm, (lo, hi) in {"train": (tra, trb), "val": (va, vb), "test": (ta, tb)}.items()}
        n_days = {"train": trb - tra + 1, "val": vb - va + 1, "test": tb - ta + 1}
        if K == 10 and cal == "val":
            t = cl["test"]
            ct = ca[ca.split == "test"]
            desc[f"B={B}"] = {"benign_stage1_per_test_day": round(len(t) / n_days["test"], 1),
                              "benign_frac_user_recurrent": round(float((t.r_user > 0).mean()), 3),
                              "chain_frac_user_recurrent": round(float((ct.r_user > 0).mean()), 3),
                              "benign_frac_dst_recurrent": round(float((t.r_dst > 0).mean()), 3),
                              "chain_frac_dst_recurrent": round(float((ct.r_dst > 0).mean()), 3)}
            log("recurrence", desc[f"B={B}"])
        # stage-2 scorers
        tr = pd.concat([cl["train"], ca[ca.split == "train"]])
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=50, l2_regularization=1.0,
                                            class_weight="balanced", random_state=args.seed)
        gb.fit(tr[FEATS], tr.y)
        scorers = {
            "none (Path-GLR)": lambda df: df.W.to_numpy(),
            "rule: novelty first": lambda df: df.W.to_numpy() - 1e3 * (df.r_user + df.r_edge).to_numpy(),
            "learned triage": lambda df: gb.decision_function(df[FEATS]),
        }
        cal_set = "val" if cal == "val" else "test"
        for sname, f in scorers.items():
            if K == 1 and sname != "none (Path-GLR)":
                continue
            h2 = budget_threshold(f(cl[cal_set]), n_days[cal_set], B)
            fp = float((f(cl["test"]) >= h2).sum() / n_days["test"])
            ct = ca[ca.split == "test"]
            passed = pd.Series(f(ct) >= h2, index=ct.index)
            r = {"B": B, "K": K, "calibration": cal, "stage2": sname, "h1": round(h, 3),
                 "fp_final_per_test_day": round(fp, 1),
                 "stage1_chain_alerts_test": int(len(ct)), **recall_table(ct, passed, links, noisy)}
            rows.append(r)
            log(f"B={B:4d} K={K:2d} {cal:3s} {sname:22s} test recall {r['test.recall']:.3f} "
                f"noisy {r['test_noisy.recall']:.3f} quiet {r['test_quiet.recall']:.3f} "
                f"decoy {r['test_decoy.recall']:.3f} dpr {r['test.dpr']:.3f} fp/day {fp:.1f}")
        if K == 10 and cal == "eq":
            imp = dict(zip(FEATS, np.round(perm_importance(gb, cl["test"], ca[ca.split == "test"]), 4)))
            desc[f"perm_importance_B={B}"] = imp
            log("permutation AUC drop", imp)
    df = pd.DataFrame(rows)
    Path(f"runs/triage_seed{args.seed}.json").write_text(json.dumps({"rows": rows, "descriptives": desc},
                                                                    indent=1, default=float))
    df.to_csv(f"runs/triage_seed{args.seed}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


def perm_importance(gb, neg, pos, seed=0):
    from sklearn.metrics import roc_auc_score
    X = pd.concat([neg, pos])
    y = X.y.to_numpy()
    base = roc_auc_score(y, gb.decision_function(X[FEATS]))
    rng = np.random.default_rng(seed)
    out = []
    for f in FEATS:
        Xp = X[FEATS].copy()
        Xp[f] = rng.permutation(Xp[f].to_numpy())
        out.append(base - roc_auc_score(y, gb.decision_function(Xp)))
    return np.array(out)


if __name__ == "__main__":
    main()
