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

import pickle

from chainid.evidence import ComponentPValueEvidence, PValueEvidence, RareEdgeRuleEvidence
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
COLS = {"auth": "time, src_user u, src_host a, dst_host b, dst_user du, s_uh, s_sd, s_ctx, s_time, s_fan, remote, cred_switch, score",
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


def evidence(c, name: str):
    """pcalc / pcal: label-free e-values; rule: rare-edge path baseline; learned<s>: the evidence model trained on
    LANL benchmark seed s (injected chains only), transferred unchanged and re-centred on OpTC benign days."""
    if name.startswith("learned"):
        em = pickle.load(open(f"runs/evidence_seed{name[7:]}.pkl", "rb"))
        for kind in SCORES:
            ref = pd.concat([load_day(c, kind, d) for d in range(REF[0], REF[1] + 1)])
            em.norm[kind] = 0.0
            em.normalize(kind, ref)
        return em
    comp = name in ("pcalc", "rule")
    em = RareEdgeRuleEvidence() if name == "rule" else (ComponentPValueEvidence(0.5) if comp else PValueEvidence(0.5))
    for kind in SCORES:
        ref = pd.concat([load_day(c, kind, d) for d in range(REF[0], REF[1] + 1)])
        em.fit_benign(kind, ref if comp else ref.score.to_numpy())
    return em


def red_labels():
    """Labelled malicious process starts by domain users (Nikulshin & Talhi labels), in our time/host coordinates."""
    lab = pd.read_parquet("data/optc/labels/malicious.parquet")
    lab = lab[(lab.object == "PROCESS") & (lab.action == "CREATE")].copy()
    m = lab.user.fillna("").str.extract(r"^SYSTEMIA(?:COM|\.COM)\\(.+)$", expand=False)
    lab = lab[m.notna() & ~m.fillna("").str.endswith("$")].assign(u="U_" + m.str.lower())
    t = (pd.to_datetime(lab.timestamp, utc=True, format="ISO8601") - pd.Timestamp("2019-09-16T04:00:00Z")).dt.total_seconds() + 1
    lab["t"] = t.astype(np.int64)
    lab["host"] = "C" + lab.hostname.str.extract(r"(\d+)", expand=False).astype(int).astype(str)
    lab["process"] = lab.image_path.fillna("").str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1].str.lower()
    lab["d"] = (lab.t - 1) // 86400 + 1
    return lab[(lab.d >= TEST[0]) & (lab.d <= TEST[1])]


def mark_red(days, lab):
    """Flag the converted events that belong to the red-team campaign: process starts matching a labelled malicious
    process start (user, host, second, image), and logon sessions of a red user onto a host where that user ran
    labelled malicious processes, within that user-day's red-team activity window."""
    key = set(zip(lab.u, lab.host, lab.t, lab.process))
    win = lab.groupby(["u", "host", "d"]).t.agg(["min", "max"])
    for d, kd in days.items():
        p = kd["proc"]
        p["red"] = [(u, h, t, pr) in key for u, h, t, pr in zip(p.u, p.a, p.time, p.process)] if len(p) else []
        a = kd["auth"]
        red = np.zeros(len(a), bool)
        for i, (u, h, t) in enumerate(zip(a.u, a.b, a.time)):
            w = win.get((u, h, d)) if False else (win.loc[(u, h, d)] if (u, h, d) in win.index else None)
            if w is not None and w["min"] - 600 <= t <= w["max"]:
                red[i] = True
        a["red"] = red


def main():
    score()
    c = con()
    COLS["proc"] = COLS["proc"] + ", process"
    days = {d: {k: load_day(c, k, d) for k in SCORES} for d in DAYS}
    users = pd.Index(pd.unique(pd.concat([days[d][k][x] for d in DAYS for k in SCORES for x in ("u", "du")])))
    hosts = pd.Index(pd.unique(pd.concat([days[d][k][x] for d in DAYS for k in SCORES for x in ("a", "b")])))
    nu, nn = len(users), len(users) + len(hosts)
    lab = red_labels()
    mark_red(days, lab)
    n_red = sum(int(days[d][k].red.sum()) for d in DAYS for k in SCORES)
    log(f"{nu} users, {len(hosts)} hosts; {len(lab)} labelled malicious process starts, {n_red} matched red events")

    def arrays(em):
        out = {}
        for d in DAYS:
            parts = []
            for k in SCORES:
                df = days[d][k]
                ui, du = users.get_indexer(df.u), users.get_indexer(df.du)
                parts.append(pd.DataFrame({"t": df.time.to_numpy(np.int64), "u": ui,
                                           "a": hosts.get_indexer(df.a) + nu, "b": hosts.get_indexer(df.b) + nu,
                                           "du": np.where(du != ui, du, -1), "lam": em.llr(k, df),
                                           "chain": np.where(df.red.to_numpy(bool), 0, -1)}))
            z = pd.concat(parts).sort_values(["t", "chain"], kind="stable")
            out[d] = {k: z[k].to_numpy() for k in z}
        # the whole campaign is one chain; pos indexes its events in time order
        pos = 0
        for d in DAYS:
            ch = out[d]["chain"] >= 0
            out[d]["pos"] = np.zeros(len(ch), np.int64)
            out[d]["pos"][ch] = np.arange(pos, pos + ch.sum())
            pos += int(ch.sum())
        ev = pd.concat([pd.DataFrame({k: out[d][k][out[d]["chain"] >= 0] for k in ("t", "u", "a", "b", "lam")})
                        for d in DAYS], ignore_index=True)
        ev["d"] = (ev.t - 1) // 86400 + 1
        return out, ev

    def run(cfg, arr, n_ev, hs=()):
        e = Engine(nn, nu, 12, 1, n_ev, hs=hs, mode=cfg["mode"], alpha=0.0, beta=cfg.get("beta", float(np.log(3))),
                   selfnorm=cfg.get("selfnorm", True), max_hops=cfg.get("L", 8), horizon_days=10.0)
        for d in DAYS:
            z = arr[d]
            e.feed(z["t"], z["u"], z["a"], z["b"], z["du"], z["lam"], z["chain"], z["pos"])
        return e

    configs = [{"name": "point raw", "mode": POINT, "selfnorm": False},
               {"name": "rare-edge path count", "mode": PATH, "L": 8, "selfnorm": False, "beta": 0.0},
               {"name": "point(lam')", "mode": POINT},
               {"name": "user-CUSUM(lam')", "mode": USER_CUSUM},
               {"name": "path-GLR L=8", "mode": PATH, "L": 8},
               {"name": "path-GLR L=4", "mode": PATH, "L": 4}]
    allB = BUDGETS + [f"{b}eq" for b in BUDGETS]
    rows, half = [], {}
    only = os.environ.get("OPTC_CONFIGS", "")
    if only:
        configs = [g for g in configs if g["name"] in only.split(",")]
    for ev_name in os.environ.get("OPTC_EVIDENCE", "pcalc,pcal").split(","):
        em = evidence(c, ev_name)
        arr, ev = arrays(em)
        t_start = int(ev.t.min())
        ud = ev.groupby(["u", "d"]).size().index
        for cfg in configs:
            e1 = run(cfg, arr, len(ev))
            # benign-only statistics (campaign events are isolated in shadow memory, as in the LANL protocol)
            def thr(lo, hi, budgets):
                vm = e1.umax[:, lo:hi + 1].ravel()
                vm = np.sort(vm[np.isfinite(vm)])[::-1]
                n = hi - lo + 1
                return [float(vm[min(int(B * n) - 1, len(vm) - 1)]) for B in budgets]
            hs = thr(*VAL, BUDGETS) + thr(*TEST, BUDGETS) + thr(*TEST, [B / 2 for B in BUDGETS])
            e2 = run(cfg, arr, len(ev), hs)
            W = e2.out_W[:len(ev)]
            r = {"evidence": ev_name, "config": cfg["name"]}
            hits = {}
            for j, B in enumerate(allB):
                fa = e2.first_alert[ev.u.to_numpy(), ev.d.to_numpy(), j]
                hit = (W >= hs[j]) & (fa > ev.t.to_numpy())          # attributable: user-day not alerted earlier
                hits[B] = hit
                first = int(np.argmax(hit)) if hit.any() else None
                r[f"detected@{B}"] = bool(hit.any())
                r[f"hours_to_detect@{B}"] = round((ev.t[first] - t_start) / 3600, 2) if first is not None else None
                r[f"dpr@{B}"] = round((first + 1) / len(ev), 4) if first is not None else None
                r[f"userday_recall@{B}"] = round(float(pd.Series(hit).groupby([ev.u, ev.d]).any().mean()), 3)
                r[f"lenient_userday_recall@{B}"] = round(float(pd.Series(W >= hs[j]).groupby([ev.u, ev.d]).any().mean()), 3)
                r[f"benign_alerts_per_day@{B}"] = round(float((e2.first_alert[:, TEST[0]:TEST[1] + 1, j] < NEVER).sum()
                                                              / (TEST[1] - TEST[0] + 1)), 1)
            k0 = 2 * len(BUDGETS)
            half[(ev_name, cfg["name"])] = (W >= np.array(hs[k0:])[:, None]) & np.stack(
                [e2.first_alert[ev.u.to_numpy(), ev.d.to_numpy(), k0 + j] > ev.t.to_numpy() for j in range(len(BUDGETS))])
            rows.append(r)
            log(ev_name, cfg["name"], {k: v for k, v in r.items() if k.startswith(("detected", "hours", "userday"))})
        if (ev_name, "point raw") not in half or (ev_name, "path-GLR L=8") not in half:
            continue
        A, P = half[(ev_name, "point raw")], half[(ev_name, "path-GLR L=8")]
        r = {"evidence": ev_name, "config": "union[point raw + path-GLR L=8]"}
        for j, B in enumerate(BUDGETS):
            hit = A[j] | P[j]
            first = int(np.argmax(hit)) if hit.any() else None
            r[f"detected@{B}eq"] = bool(hit.any())
            r[f"hours_to_detect@{B}eq"] = round((ev.t[first] - t_start) / 3600, 2) if first is not None else None
            r[f"dpr@{B}eq"] = round((first + 1) / len(ev), 4) if first is not None else None
            r[f"userday_recall@{B}eq"] = round(float(pd.Series(hit).groupby([ev.u, ev.d]).any().mean()), 3)
        rows.append(r)
        log(ev_name, r)
    res = {"n_users": nu, "n_hosts": len(hosts), "n_red_events": len(ev), "n_red_userdays": len(ud),
           "red_userdays": [list(map(str, (users[u], d))) for u, d in ud], "rows": rows}
    Path(f"runs/optc{TAG}{os.environ.get('OPTC_OUT', '')}.json").write_text(json.dumps(res, indent=1, default=float))
    df = pd.DataFrame(rows)
    df.to_csv(f"runs/optc{TAG}{os.environ.get('OPTC_OUT', '')}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["evidence", "config"] + [f"userday_recall@{B}" for B in allB] + [f"dpr@{B}" for B in allB]
    print(df[[c for c in cols if c in df]].to_string(index=False))


if __name__ == "__main__":
    main()
