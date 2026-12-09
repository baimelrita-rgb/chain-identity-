"""Real-attack validation on DARPA OpTC (corrected release): label-free Path-GLR vs point detection.

No injected chains and no attack labels are used for training. The OpTC red-team campaign (23-25 Sep 2019,
~30 hosts, credential switches zleazer -> Administrator -> bantonio / sysadmin / ...) is the test target.

Days: 1 = 2019-09-16 ... 10 = 2019-09-25.  warmup 1-3, benign reference 4-5 (label-free calibration),
validation 6-7 (deployable thresholds), test 8-10 (red team).

    PYTHONPATH=src:scripts python scripts/run_optc.py
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from chainid.evidence import ComponentPValueEvidence, PValueEvidence
from chainid.pathglr import NEVER, PATH, POINT, USER_CUSUM, Engine
from chainid.point_detector import ProcRarityDetector, RarityDetector

import os
OPTC = Path(os.environ.get("OPTC_DIR", "data/processed/optc"))
FIRST = int(os.environ.get("OPTC_FIRST_DAY", "1"))    # early run without days 1-3: OPTC_FIRST_DAY=4
DAYS = range(FIRST, 11)
REF, VAL, TEST = ((4, 5), (6, 7), (8, 10)) if FIRST <= 3 else ((5, 5), (6, 7), (8, 10))
TAG = "" if FIRST == 1 else f"_from{FIRST}"
BUDGETS = [1, 3, 10]
SCORES = {"auth": "scores", "proc": "proc_scores"}
COLS = {"auth": "time, src_user u, src_host a, dst_host b, dst_user du, s_uh, s_sd, s_ctx, s_time, s_fan, score",
        "proc": "time, \"user\" u, host a, host b, \"user\" du, s_hp, s_up, s_uh, s_time, score"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def con():
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    return c


def score():
    for kind, cls, src in (("auth", RarityDetector, "auth"), ("proc", ProcRarityDetector, "proc")):
        dst = OPTC / SCORES[kind]
        if (dst / "day=10.parquet").exists():
            continue
        tmp = OPTC / f"{SCORES[kind]}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        cls(OPTC / src, tmp).run(FIRST, 10, log=lambda r: log(kind, r))
        shutil.rmtree(dst, ignore_errors=True)
        tmp.rename(dst)


def load_day(c, kind, d):
    return c.execute(f"select {COLS[kind]} from '{OPTC}/{SCORES[kind]}/day={d:02d}.parquet'").df()


def evidence(c, comp: bool):
    em = ComponentPValueEvidence(0.5) if comp else PValueEvidence(0.5)
    for kind in SCORES:
        ref = pd.concat([load_day(c, kind, d) for d in range(REF[0], REF[1] + 1)])
        em.fit_benign(kind, ref if comp else ref.score.to_numpy())
    return em


def red_truth(c):
    """Red-team user-days from the labelled malicious process starts (Nikulshin & Talhi labels)."""
    lab = pd.read_parquet("data/optc/labels/malicious.parquet")
    lab = lab[(lab.object == "PROCESS") & (lab.action == "CREATE")].copy()
    m = lab.user.fillna("").str.extract(r"^SYSTEMIA(?:COM|\.COM)\\(.+)$", expand=False)
    lab = lab[m.notna() & ~m.fillna("").str.endswith("$")].assign(u="U_" + m.str.lower())
    t = (pd.to_datetime(lab.timestamp, utc=True, format="ISO8601") - pd.Timestamp("2019-09-16T04:00:00Z")).dt.total_seconds() + 1
    lab = lab.assign(t=t.astype(np.int64), d=(t.astype(np.int64) - 1) // 86400 + 1)
    rt = lab.groupby(["u", "d"]).agg(t0=("t", "min"), n=("t", "size")).reset_index()
    return rt[(rt.d >= TEST[0]) & (rt.d <= TEST[1])].reset_index(drop=True)


def main():
    score()
    c = con()
    days = {d: {k: load_day(c, k, d) for k in SCORES} for d in DAYS}
    users = pd.Index(pd.unique(pd.concat([days[d][k][x] for d in DAYS for k in SCORES for x in ("u", "du")])))
    hosts = pd.Index(pd.unique(pd.concat([days[d][k][x] for d in DAYS for k in SCORES for x in ("a", "b")])))
    nu, nn = len(users), len(users) + len(hosts)
    rt = red_truth(c)
    rt["ui"] = users.get_indexer(rt.u)
    log(f"{nu} users, {len(hosts)} hosts; red-team user-days {len(rt)} ({rt.ui.ge(0).sum()} seen in the stream)")
    rt = rt[rt.ui >= 0].reset_index(drop=True)
    red_set = set(zip(rt.ui, rt.d))

    def arrays(em):
        out = {}
        for d in DAYS:
            parts = []
            for k in SCORES:
                df = days[d][k]
                ui, du = users.get_indexer(df.u), users.get_indexer(df.du)
                parts.append(pd.DataFrame({"t": df.time.to_numpy(np.int64), "u": ui,
                                           "a": hosts.get_indexer(df.a) + nu, "b": hosts.get_indexer(df.b) + nu,
                                           "du": np.where(du != ui, du, -1), "lam": em.llr(k, df)}))
            z = pd.concat(parts).sort_values("t", kind="stable")
            out[d] = {k: z[k].to_numpy() for k in z} | {"chain": np.full(len(z), -1, np.int64),
                                                        "pos": np.zeros(len(z), np.int64)}
        return out

    def run(cfg, arr, hs=()):
        e = Engine(nn, nu, 12, 1, 1, hs=hs, mode=cfg["mode"], alpha=0.0, beta=float(np.log(3)),
                   selfnorm=cfg.get("selfnorm", True), max_hops=cfg.get("L", 8), horizon_days=10.0)
        for d in DAYS:
            z = arr[d]
            e.feed(z["t"], z["u"], z["a"], z["b"], z["du"], z["lam"], z["chain"], z["pos"])
        return e

    configs = [{"name": "point raw", "mode": POINT, "selfnorm": False},
               {"name": "point(lam')", "mode": POINT},
               {"name": "user-CUSUM(lam')", "mode": USER_CUSUM},
               {"name": "path-GLR L=8", "mode": PATH, "L": 8},
               {"name": "path-GLR L=4", "mode": PATH, "L": 4}]
    rows, half = [], {}
    for ev_name in ("pcalc", "pcal"):
        em = evidence(c, ev_name == "pcalc")
        arr = arrays(em)
        for cfg in configs:
            e1 = run(cfg, arr)
            # benign user-days: all val days; on test days every user-day that is not a red-team user-day
            def thr(lo, hi, budgets, excl_red=False):
                vals = []
                for d in range(lo, hi + 1):
                    v = e1.umax[:, d].copy()
                    if excl_red:
                        v[[u for (u, dd) in red_set if dd == d]] = -np.inf
                    vals.append(v)
                vm = np.sort(np.concatenate(vals)[np.isfinite(np.concatenate(vals))])[::-1]
                n = hi - lo + 1
                return [float(vm[min(int(B * n) - 1, len(vm) - 1)]) if len(vm) else np.inf for B in budgets]
            hs = thr(*VAL, BUDGETS) + thr(*TEST, BUDGETS, True) + thr(*TEST, [B / 2 for B in BUDGETS], True)
            e2 = run(cfg, arr, hs)
            r = {"evidence": ev_name, "config": cfg["name"]}
            fa_rt = e2.first_alert[rt.ui.to_numpy(), rt.d.to_numpy()]
            for j, B in enumerate(BUDGETS + [f"{b}eq" for b in BUDGETS]):
                hit = fa_rt[:, j] < NEVER
                after = hit & (fa_rt[:, j] >= rt.t0.to_numpy())
                r[f"userday_recall@{B}"] = round(float(hit.mean()), 3)
                r[f"userday_recall_after_start@{B}"] = round(float(after.mean()), 3)
                r[f"user_recall@{B}"] = round(float(pd.Series(hit).groupby(rt.u).any().mean()), 3)
                det = fa_rt[after, j]
                r[f"first_alert_h@{B}"] = (round(float((det.min() - rt.t0.min()) / 3600), 2) if len(det) else None)
                tm = e2.first_alert[:, TEST[0]:TEST[1] + 1, j] < NEVER
                for (u, dd) in red_set:
                    tm[u, dd - TEST[0]] = False
                r[f"benign_alerts_per_day@{B}"] = round(float(tm.sum() / (TEST[1] - TEST[0] + 1)), 1)
            half[(ev_name, cfg["name"])] = fa_rt[:, 2 * len(BUDGETS):]
            rows.append(r)
            log(ev_name, cfg["name"], {k: v for k, v in r.items() if k.startswith(("userday_recall_after", "first"))})
        # two-detector union, each at half the budget (equal-FA thresholds on benign test user-days)
        A, P = half[(ev_name, "point raw")], half[(ev_name, "path-GLR L=8")]
        r = {"evidence": ev_name, "config": "union[point raw + path-GLR L=8]"}
        for j, B in enumerate(BUDGETS):
            fa = np.minimum(A[:, j], P[:, j])
            hit = fa < NEVER
            r[f"userday_recall@{B}eq"] = round(float(hit.mean()), 3)
            r[f"userday_recall_after_start@{B}eq"] = round(float((hit & (fa >= rt.t0.to_numpy())).mean()), 3)
            r[f"user_recall@{B}eq"] = round(float(pd.Series(hit).groupby(rt.u).any().mean()), 3)
        rows.append(r)
        log(ev_name, r)
    res = {"n_users": nu, "n_hosts": len(hosts), "red_userdays": rt[["u", "d", "t0", "n"]].to_dict("records"),
           "rows": rows}
    Path(f"runs/optc{TAG}.json").write_text(json.dumps(res, indent=1, default=float))
    df = pd.DataFrame(rows)
    df.to_csv(f"runs/optc{TAG}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["evidence", "config"] + [f"userday_recall_after_start@{B}" for B in BUDGETS] + \
           [f"userday_recall_after_start@{B}eq" for B in BUDGETS] + [f"benign_alerts_per_day@{B}" for B in BUDGETS]
    print(df[[c for c in cols if c in df]].to_string(index=False))


if __name__ == "__main__":
    main()
