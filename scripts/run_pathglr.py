"""Path-GLR on the injected-chain benchmark (isolated protocol, attributable alerts).

    PYTHONPATH=src python scripts/run_pathglr.py --seed 0

1. Evidence model lam (chainid.evidence): trained on TRAIN-split chain links vs benign events of the train
   days, one model per kind (auth, proc).
2. Day cache: every clean auth LogOn and process-start event of days 1-58 plus every observed chain link,
   encoded as (t, user node, src host node, dst host node, dst user node, lam, chain, pos), time-sorted;
   stored in data/pathglr/seed=S/day=XX.npz.
3. For each configuration (point / per-user CUSUM / path-GLR with alpha x beta grid): pass 1 over the clean
   stream gives max W per user-day -> thresholds h for budgets of B alerting user-days per day on the
   validation days 55-58; pass 2 records each user's first clean alert time per day. A chain is detected
   at its first event with W >= h whose user has not already alerted on the clean stream earlier that day.
4. Path-GLR uses the theory value alpha = 1; beta in {log 3, 2, 3} is selected on VALIDATION chains (recall
   at 100/day). Ablations: raw vs self-normalized lam, per-user CUSUM, no branching cost, no
   self-normalization. All configurations are reported on test.

Output: runs/pathglr_seed{S}.json and .csv
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from chainid.evidence import FEATURES, ComponentPValueEvidence, EvidenceModel, PValueEvidence, RareEdgeRuleEvidence
from chainid.metrics import ChainResult, summarize
from chainid.pathglr import PATH, POINT, USER_CUSUM, Engine

LANL = Path("data/processed/lanl")
SPLITS = {k: tuple(v) for k, v in yaml.safe_load(open("configs/data.yaml"))["lanl"]["split_days"].items()}
BUDGETS = [10, 100, 1000]
DAYS = range(1, 59)
SCORES = {"auth": "scores", "proc": "proc_scores"}
KINDS = list(SCORES)                  # streams that feed the engine (--kinds auth for the auth-only ablation)
BREAK = [0.0]                         # adaptive adversary: probability of breaking the path before a step
EVIDENCE = ["learned"]                # "learned" (supervised LLR) or "pcal" (label-free p-value e-calibrator)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def con():
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    return c


def files(kind, a, b):
    return "[" + ", ".join(f"'{LANL}/{SCORES[kind]}/day={d:02d}.parquet'" for d in range(a, b + 1)) + "]"


def train_evidence(links: pd.DataFrame, seed: int, n_neg: int) -> tuple[EvidenceModel, dict]:
    if EVIDENCE[0] in ("pcal", "pcalc", "rule"):
        return pcal_evidence(links, seed, n_neg)
    em, diag, c = EvidenceModel(seed), {}, con()
    (ta, tb), (va, vb) = SPLITS["train"], SPLITS["val"]
    for kind in KINDS:
        cols = ", ".join(FEATURES[kind])
        pos = links[(links.split == "train") & (links.kind == kind) & links.score.notna()]
        neg = c.execute(f"select {cols} from read_parquet({files(kind, ta, tb)}) "
                        f"using sample {n_neg} rows (reservoir, {seed})").df()
        em.fit(kind, pos, neg)
        hold = c.execute(f"select {cols} from read_parquet({files(kind, ta, tb)}) "
                         f"using sample {n_neg} rows (reservoir, {seed + 1})").df()
        log_e0 = em.normalize(kind, hold)            # E_0[e^lam] = 1 on held-out benign train-day events
        vneg = c.execute(f"select {cols} from read_parquet({files(kind, va, vb)}) "
                         f"using sample 200000 rows (reservoir, {seed})").df()
        vpos = links[(links.split == "val") & (links.kind == kind) & links.score.notna()]
        ln, lp = em.llr(kind, vneg), em.llr(kind, vpos)
        from sklearn.metrics import roc_auc_score
        diag[kind] = {"n_pos_train": len(pos), "n_neg_train": len(neg), "log_E0_exp_lam_before_norm": round(log_e0, 3),
                      "val_benign_mean_llr": round(float(ln.mean()), 3),
                      "val_benign_frac_llr_gt0": round(float((ln > 0).mean()), 4),
                      "val_chain_mean_llr": round(float(lp.mean()), 3),
                      "val_auc": round(float(roc_auc_score(np.r_[np.zeros(len(ln)), np.ones(len(lp))],
                                                           np.r_[ln, lp])), 4)}
        log(f"evidence[{kind}]", diag[kind])
    return em, diag


def pcal_evidence(links: pd.DataFrame, seed: int, n_ref: int):
    """Label-free evidence: benign reference = point-detector scores of a sample of train-day events."""
    from sklearn.metrics import roc_auc_score
    comp = EVIDENCE[0] in ("pcalc", "rule")
    em = RareEdgeRuleEvidence() if EVIDENCE[0] == "rule" else (ComponentPValueEvidence(0.5) if comp else PValueEvidence(0.5))
    diag, c = {}, con()
    (ta, tb), (va, vb) = SPLITS["train"], SPLITS["val"]
    for kind in KINDS:
        cols = ", ".join(ComponentPValueEvidence.COMPONENTS[kind] + (["cred_switch"] if kind == "auth" else [])) if comp else "score"
        ref = c.execute(f"select {cols} from read_parquet({files(kind, ta, tb)}) "
                        f"using sample {n_ref} rows (reservoir, {seed})").df()
        em.fit_benign(kind, ref if comp else ref.score.to_numpy())
        vneg = c.execute(f"select {cols} from read_parquet({files(kind, va, vb)}) "
                         f"using sample 200000 rows (reservoir, {seed})").df()
        vpos = links[(links.split == "val") & (links.kind == kind) & links.score.notna()]
        ln, lp = em.llr(kind, vneg), em.llr(kind, vpos)
        diag[kind] = {"evidence": f"{EVIDENCE[0]} kappa=0.5", "val_E0_exp_lam": round(float(np.exp(ln).mean()), 3),
                      "val_benign_mean_llr": round(float(ln.mean()), 3), "val_chain_mean_llr": round(float(lp.mean()), 3),
                      "val_auc": round(float(roc_auc_score(np.r_[np.zeros(len(ln)), np.ones(len(lp))], np.r_[ln, lp])), 4)}
        log(f"evidence[{kind}]", diag[kind])
    return em, diag


class Vocab:
    def __init__(self, links: pd.DataFrame):
        c = con()
        users = c.execute(f"""select distinct x from (
            select src_user x from read_parquet('{LANL}/scores/*.parquet') union
            select dst_user from read_parquet('{LANL}/scores/*.parquet') union
            select "user" from read_parquet('{LANL}/proc_scores/*.parquet'))""").df().x
        hosts = c.execute(f"""select distinct x from (
            select src_host x from read_parquet('{LANL}/scores/*.parquet') union
            select dst_host from read_parquet('{LANL}/scores/*.parquet') union
            select host from read_parquet('{LANL}/proc_scores/*.parquet'))""").df().x
        extra_u = pd.concat([links.user, links.get("dst_user", pd.Series(dtype=str))]).dropna()
        self.users = pd.Index(pd.unique(pd.concat([users, extra_u]).astype(str)))
        self.hosts = pd.Index(pd.unique(pd.concat([hosts, links.src, links.dst]).dropna().astype(str)))
        self.nu = len(self.users)

    def u(self, s: pd.Series) -> np.ndarray:
        return self.users.get_indexer(s.astype(str)).astype(np.int64)

    def h(self, s: pd.Series) -> np.ndarray:
        return self.hosts.get_indexer(s.astype(str)).astype(np.int64) + self.nu


def chain_events(links, vocab, em):
    ev = links[links.kind.isin(KINDS) & links.observed.astype(bool) & links.score.notna()].copy()
    ev["lam"] = 0.0
    for kind in KINDS:
        m = ev.kind == kind
        ev.loc[m, "lam"] = em.llr(kind, ev[m])
    ev["u"] = vocab.u(ev.user)
    ev["a"] = vocab.h(ev.src)
    ev["b"] = np.where(ev.kind == "auth", vocab.h(ev.dst), ev.a)
    du = vocab.u(ev.dst_user.fillna(ev.user)) if "dst_user" in ev else ev.u.to_numpy()
    ev["du"] = np.where((ev.kind == "auth") & (du != ev.u), du, -1)
    ev["day"] = (ev.t - 1) // 86400 + 1
    ev["pos"] = np.arange(len(ev))
    if BREAK[0] > 0:
        ev = break_paths(ev, vocab, BREAK[0])
    return ev.reset_index(drop=True)


def break_paths(ev, vocab, p, seed=7):
    """Adaptive adversary that knows Path-GLR and breaks its paths: before each step, with probability p, the
    attacker switches to a fresh compromised identity on fresh hosts that share no entity with the earlier
    steps. Implemented by splitting each chain into segments and mapping the user and host nodes of every
    segment after the first to random other real users / hosts (consistently within the segment), so the
    segments cannot be linked. Per-event evidence is kept, so the test isolates the value of linking."""
    rng = np.random.default_rng(seed)
    ev = ev.sort_values(["chain_id", "t"]).copy()
    nh = len(vocab.hosts)
    for cid, idx in ev.groupby("chain_id").groups.items():
        steps = ev.loc[idx]
        new_seg = np.r_[False, rng.random(len(steps) - 1) < p].cumsum()
        for s in np.unique(new_seg[new_seg > 0]):
            m = idx[new_seg == s]
            umap, hmap = {}, {}
            def U(x):
                if x < 0:
                    return x
                return umap.setdefault(x, int(rng.integers(vocab.nu)))
            def Hh(x):
                return hmap.setdefault(x, int(rng.integers(nh)) + vocab.nu)
            ev.loc[m, "u"] = [U(x) for x in ev.loc[m, "u"]]
            ev.loc[m, "du"] = [U(x) for x in ev.loc[m, "du"]]
            ev.loc[m, "a"] = [Hh(x) for x in ev.loc[m, "a"]]
            ev.loc[m, "b"] = [Hh(x) for x in ev.loc[m, "b"]]
    ev = ev.sort_values("pos")
    return ev


def build_cache(cache: Path, vocab: Vocab, em: EvidenceModel, cev: pd.DataFrame, chain_idx: dict):
    cache.mkdir(parents=True, exist_ok=True)
    c = con()
    for d in DAYS:
        f = cache / f"day={d:02d}.npz"
        au = c.execute(f"select time, src_user, src_host, dst_host, dst_user, {', '.join(FEATURES['auth'])}, score "
                       f"from '{LANL}/scores/day={d:02d}.parquet'").df()
        pr = c.execute(f"select time, \"user\", host, {', '.join(FEATURES['proc'])}, score "
                       f"from '{LANL}/proc_scores/day={d:02d}.parquet'" + ("" if "proc" in KINDS else " limit 0")).df()
        ch = cev[cev.day == d]
        u_au, u_pr = vocab.u(au.src_user), vocab.u(pr.user)
        du = vocab.u(au.dst_user)
        h_pr = vocab.h(pr.host)
        t = np.r_[au.time, pr.time, ch.t].astype(np.int64)
        arr = {
            "t": t,
            "u": np.r_[u_au, u_pr, ch.u].astype(np.int64),
            "a": np.r_[vocab.h(au.src_host), h_pr, ch.a].astype(np.int64),
            "b": np.r_[vocab.h(au.dst_host), h_pr, ch.b].astype(np.int64),
            "du": np.r_[np.where(du != u_au, du, -1), np.full(len(pr), -1), ch.du].astype(np.int64),
            "lam": np.r_[em.llr("auth", au), em.llr("proc", pr) if len(pr) else np.zeros(0), ch.lam].astype(np.float64),
            "chain": np.r_[np.full(len(au) + len(pr), -1), ch.chain_id.map(chain_idx)].astype(np.int64),
            "pos": np.r_[np.zeros(len(au) + len(pr)), ch.pos].astype(np.int64),
        }
        o = np.lexsort((arr["chain"] >= 0, t))            # time order; clean before chain on ties
        np.savez(f, **{k: v[o] for k, v in arr.items()})
        if d % 10 == 0:
            log(f"cache day {d}: {len(au):,} auth + {len(pr):,} proc + {len(ch)} chain events")


def run_pass(cache, cfg, hs, n_nodes, n_users, n_chains, n_ev):
    e = Engine(n_nodes, n_users, 60, n_chains, n_ev, hs=hs, mode=cfg["mode"],
               alpha=cfg.get("alpha", 1.0), beta=cfg.get("beta", float(np.log(3))),
               selfnorm=cfg.get("selfnorm", True), max_hops=cfg.get("max_hops", 8), lam_cap=cfg.get("lam_cap", 10))
    for d in DAYS:
        z = np.load(cache / f"day={d:02d}.npz")
        e.feed(z["t"], z["u"], z["a"], z["b"], z["du"], z["lam"], z["chain"], z["pos"])
    return e


def redteam_userdays(vocab) -> pd.DataFrame:
    """Real LANL red-team activity per (user, day): first red-team event time (validation on real attacks)."""
    rt = con().execute(f"""select "user", (time - 1) // 86400 + 1 d, min(time) t0, count(*) n
        from '{LANL}/redteam/*.parquet' group by all""").df()
    rt["u"] = vocab.u(rt.user)
    return rt[rt.u >= 0].reset_index(drop=True)


def evaluate(cfg, cache, vocab, cev, links, n_chains):
    n_nodes = vocab.nu + len(vocab.hosts)
    e1 = run_pass(cache, cfg, [], n_nodes, vocab.nu, n_chains, len(cev))
    (va, vb), (ta, tb) = SPLITS["val"], SPLITS["test"]
    def thresholds(lo, hi, budgets=BUDGETS):
        vm = e1.umax[:, lo:hi + 1].ravel()
        vm = np.sort(vm[np.isfinite(vm)])[::-1]
        return [float(vm[int(B * (hi - lo + 1)) - 1]) for B in budgets]
    # deployable thresholds from validation days, plus an "equal false-alarm" control: thresholds set on the
    # clean TEST days so that every method produces exactly B benign alerting user-days per test day
    hs = thresholds(va, vb)
    hs_eq = thresholds(ta, tb)
    hs_half = thresholds(ta, tb, [B / 2 for B in BUDGETS])    # half budgets for the two-detector union
    e2 = run_pass(cache, cfg, hs + hs_eq + hs_half, n_nodes, vocab.nu, n_chains, len(cev))
    W = e2.out_W[:len(cev)]
    tm = e1.umax[:, ta:tb + 1]
    out = {"config": cfg["name"], **{k: v for k, v in cfg.items() if k != "name"}}
    per_chain = pd.DataFrame(index=links.chain_id.unique())
    link_times = links.sort_values("t").groupby("chain_id").t.apply(list).to_dict()
    meta = links.groupby("chain_id")[["split", "is_decoy"]].first()
    for j, (B, h) in enumerate(zip(BUDGETS + [f"{x}eq" for x in BUDGETS], hs + hs_eq)):
        fa = e2.first_alert[cev.u.to_numpy(), cev.day.to_numpy(), j]
        hit = (W >= h) & (fa > cev.t.to_numpy())
        first = cev[hit].groupby("chain_id").t.min()
        per_chain[f"t_detect@{B}"] = first.reindex(per_chain.index)
        out[f"h@{B}"] = round(h, 3)
        out[f"fp_test@{B}"] = round(float(np.sum(tm >= h) / (tb - ta + 1)), 1)
        for (sp, dec), g in meta.groupby(["split", "is_decoy"]):
            if sp == "train":
                continue
            sm = summarize([ChainResult(c, link_times[c], first.get(c)) for c in g.index])
            tag = f"{sp}{'_decoy' if dec else ''}"
            out[f"{tag}.recall@{B}"] = round(sm["chain_recall"], 4)
            out[f"{tag}.dpr@{B}"] = round(sm["mean_dpr_detected"], 4)
            out[f"{tag}.recall50@{B}"] = round(sm["recall@50%"], 4)
    out["_per_chain"] = per_chain.assign(config=cfg["name"])
    # benign threshold per day at each budget (B-th largest user-day maximum of that day): stationarity check
    um = e1.umax[:, 1:max(DAYS) + 1]
    srt = -np.sort(-np.where(np.isfinite(um), um, -np.inf), axis=0)
    out["daily_threshold"] = {str(B): [float(x) if np.isfinite(x) else None for x in srt[B - 1]] for B in BUDGETS}
    # validation on the real LANL red team: share of red-team user-days that alert (any time that day / at or
    # after the day's first red-team event) and share of red-team users ever alerting on a red-team day
    rt = redteam_userdays(vocab)
    for j, B in enumerate(BUDGETS + [f"{x}eq" for x in BUDGETS]):
        fa = e2.first_alert[rt.u.to_numpy(), rt.d.to_numpy(), j]
        day_hit = fa < np.iinfo(np.int32).max
        after = day_hit & (fa >= rt.t0.to_numpy())
        out[f"redteam.userday_recall@{B}"] = round(float(day_hit.mean()), 4)
        out[f"redteam.userday_recall_after_start@{B}"] = round(float(after.mean()), 4)
        out[f"redteam.user_recall@{B}"] = round(float(pd.Series(day_hit).groupby(rt.user).any().mean()), 4)
    out["redteam.n_userdays"] = len(rt)
    # state needed to evaluate a union of two detectors, each at half the budget (equal-FA thresholds)
    k0 = 2 * len(BUDGETS)
    ev_u, ev_d = cev.u.to_numpy(), cev.day.to_numpy()
    out["_half"] = {"h": hs_half, "W": W.copy(),
                    "fa": np.stack([e2.first_alert[ev_u, ev_d, k0 + j] for j in range(len(BUDGETS))], 1),
                    "rt_fa": np.stack([e2.first_alert[rt.u.to_numpy(), rt.d.to_numpy(), k0 + j]
                                       for j in range(len(BUDGETS))], 1),
                    "tm": np.stack([tm >= h for h in hs_half], 0)}
    return out


def union_rows(rows, cev, links, vocab):
    """Two detectors side by side, each with half of the analyst budget (equal-FA thresholds on test days):
    the raw point detector for loud events and Path-GLR for quiet chains. Exact attribution: a chain event
    counts if it crosses either threshold and its user has not alerted in either stream earlier that day."""
    by = {r["config"]: r for r in rows}
    pairs = [("point(lam raw)", c) for c in by if c.startswith("path-GLR") and "point(lam raw)" in by]
    rt = redteam_userdays(vocab)
    (ta, tb) = SPLITS["test"]
    link_times = links.sort_values("t").groupby("chain_id").t.apply(list).to_dict()
    meta = links.groupby("chain_id")[["split", "is_decoy"]].first()
    out = []
    for a, b in pairs:
        A, Bh = by[a]["_half"], by[b]["_half"]
        r = {"config": f"union[{a} + {b}]"}
        for j, B in enumerate(BUDGETS):
            fa = np.minimum(A["fa"][:, j], Bh["fa"][:, j])
            hit = ((A["W"] >= A["h"][j]) | (Bh["W"] >= Bh["h"][j])) & (fa > cev.t.to_numpy())
            first = cev[hit].groupby("chain_id").t.min()
            r[f"fp_test@{B}eq"] = round(float((A["tm"][j] | Bh["tm"][j]).sum() / (tb - ta + 1)), 1)
            for (sp, dec), g in meta.groupby(["split", "is_decoy"]):
                if sp == "train":
                    continue
                sm = summarize([ChainResult(c, link_times[c], first.get(c)) for c in g.index])
                tag = f"{sp}{'_decoy' if dec else ''}"
                r[f"{tag}.recall@{B}eq"] = round(sm["chain_recall"], 4)
                r[f"{tag}.dpr@{B}eq"] = round(sm["mean_dpr_detected"], 4)
            hit_rt = (np.minimum(A["rt_fa"][:, j], Bh["rt_fa"][:, j]) < np.iinfo(np.int32).max)
            r[f"redteam.userday_recall@{B}eq"] = round(float(hit_rt.mean()), 4)
            r[f"redteam.user_recall@{B}eq"] = round(float(pd.Series(hit_rt).groupby(rt.user).any().mean()), 4)
        out.append(r)
        log(f"{r['config']}: test recall " + " / ".join(f"{r[f'test.recall@{B}eq']:.3f}" for B in BUDGETS)
            + "  red-team user-days " + " / ".join(f"{r[f'redteam.userday_recall@{B}eq']:.3f}" for B in BUDGETS))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-neg", type=int, default=1_000_000)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated substrings of config names to run")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--kinds", default="auth,proc", help="streams fed to the engine, e.g. 'auth'")
    ap.add_argument("--evidence", default="learned", choices=["learned", "pcal", "pcalc", "rule"])
    ap.add_argument("--cache", default="", help="override the day-cache directory")
    ap.add_argument("--break-p", type=float, default=0.0, help="adaptive adversary: path-break probability")
    args = ap.parse_args()
    bench = Path(f"data/benchmark/seed={args.seed}")
    KINDS[:] = args.kinds.split(",")
    EVIDENCE[0] = args.evidence
    BREAK[0] = args.break_p
    sfx = ("" if set(KINDS) == set(SCORES) else "_" + "_".join(KINDS)) + ("" if args.evidence == "learned" else f"_{args.evidence}") + (f"_break{args.break_p:g}" if args.break_p else "")
    cache = Path(args.cache or f"data/pathglr/seed={args.seed}{sfx}")
    links = pd.read_parquet(bench / "links.parquet")
    em, diag = train_evidence(links, args.seed, args.n_neg)
    Path("runs").mkdir(exist_ok=True)
    pickle.dump(em, open(f"runs/evidence_seed{args.seed}{sfx}.pkl", "wb"))
    vocab = Vocab(links)
    chain_idx = {c: i for i, c in enumerate(links.chain_id.unique())}
    cev = chain_events(links, vocab, em)
    if args.rebuild_cache or not (cache / "day=58.npz").exists():
        log(f"building day cache ({vocab.nu:,} users, {len(vocab.hosts):,} hosts, {len(cev):,} chain events)")
        build_cache(cache, vocab, em, cev, chain_idx)
    lg3 = float(np.log(3))
    configs = [
        {"name": "point(lam raw)", "mode": POINT, "selfnorm": False},
        {"name": "rare-edge path count", "mode": PATH, "alpha": 0.0, "beta": 0.0, "selfnorm": False},
        {"name": "point(lam')", "mode": POINT},
        {"name": "user-CUSUM(lam')", "mode": USER_CUSUM},
        {"name": "path-GLR no branching cost (a=0)", "mode": PATH, "alpha": 0.0, "beta": lg3},
        {"name": "path-GLR no self-normalization", "mode": PATH, "alpha": 1.0, "beta": lg3, "selfnorm": False},
        {"name": "path-GLR a=0 no self-normalization", "mode": PATH, "alpha": 0.0, "beta": lg3, "selfnorm": False},
        {"name": "path-GLR a=0 b=0 (no write cost)", "mode": PATH, "alpha": 0.0, "beta": 0.0},
        {"name": "path-GLR a=0 b=2", "mode": PATH, "alpha": 0.0, "beta": 2.0},
        {"name": "path-GLR a=0 L=4", "mode": PATH, "alpha": 0.0, "beta": lg3, "max_hops": 4},
    ] + [{"name": f"path-GLR a={a} b={lg3:.2f}", "mode": PATH, "alpha": a, "beta": lg3} for a in [0.25, 0.5, 1.0]] + [
        # robust self-normalization: cap each event's contribution to the entity baseline, so that a burst of
        # strongly anomalous events (e.g. a loud attacker) cannot make its own host look normal
        {"name": f"path-GLR a=0 normcap={c}", "mode": PATH, "alpha": 0.0, "beta": lg3, "lam_cap": c} for c in [1, 2, 3]] + [
        {"name": f"point(lam') normcap={c}", "mode": POINT, "lam_cap": c} for c in [2]]
    if args.only:
        configs = [c for c in configs if any(o in c["name"] for o in args.only.split(","))]
    rows = []
    for cfg in configs:
        r = evaluate(cfg, cache, vocab, cev, links, len(chain_idx))
        rows.append(r)
        log(f"{cfg['name']:24s} test recall@10/100/1000: "
            + " / ".join(f"{r[f'test.recall@{B}']:.3f}" for B in BUDGETS)
            + f"   val@100: {r['val.recall@100']:.3f}")
    tag = f"_{args.tag}" if args.tag else ""
    unions = union_rows(rows, cev, links, vocab)
    for r in rows:
        r.pop("_half", None)
    pd.concat([r.pop("_per_chain") for r in rows]).rename_axis("chain_id").reset_index().to_parquet(
        f"runs/pathglr_seed{args.seed}{tag}_chains.parquet")
    df = pd.DataFrame(rows)
    paths = df[df["mode"] == PATH]
    best = (paths.sort_values(["val.recall@100", "val.recall@10"], ascending=False).iloc[0]["config"]
            if len(paths) else None)
    res = {"seed": args.seed, "evidence": diag, "selected_on_val": best, "rows": rows, "union": unions}
    Path(f"runs/pathglr_seed{args.seed}{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    df.to_csv(f"runs/pathglr_seed{args.seed}{tag}.csv", index=False)
    cols = ["config"] + [f"test.recall@{B}" for B in BUDGETS] + ["test.dpr@100", "test_decoy.recall@100",
                                                                  "fp_test@100", "val.recall@100"]
    pd.set_option("display.width", 250)
    print(df[cols].to_string(index=False))
    print("selected on validation:", best)


if __name__ == "__main__":
    main()
