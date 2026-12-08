"""Inject ATT&CK-derived chains into the real LANL event streams (replay principle, paper plan section 4).

Pipeline:
  1. ``Context.build``  - user/host statistics from history days only (profiles, familiar hosts, donor pools).
  2. ``generate``       - chains from the template library; every link is a *real* donor event of the right
                          kind, re-attributed to the chain's identities; timing follows the user's own profile.
  3. ``write_injected`` - real stream + injected events, per day (unchanged days are symlinked).
  The point detector is then re-run on the injected stream, so each link's signal strength is *measured*
  in context, and chains are binned into grid cells by realized signal (rejection sampling).

Re-attribution choices (documented for the paper):
  * foothold = the chain user's primary workstation (most frequent source host); redteam source hosts excluded.
  * lateral move: with prob. ``familiar_prob`` to a host the current user has used before ("blend in"),
    otherwise to a host the user never used, sampled by popularity among the user's peers' hosts.
  * identity switch: to a user who has logged on to the current host before (credential harvesting),
    otherwise a random active user.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from .injector import Template, default_constraints, sample_time_near

DAY, HOUR = 86_400, 3_600
AUTH_COLS = ["time", "src_user", "dst_user", "src_host", "dst_host",
             "auth_type", "logon_type", "orientation", "outcome"]


def _days(d: Path, a: int, b: int) -> str:
    """Parquet list for days a..b; days with no data (flows/dns miss days 25-26) are skipped."""
    return "[" + ", ".join(f"'{d}/day={i:02d}.parquet'" for i in range(a, b + 1)
                           if (d / f"day={i:02d}.parquet").exists()) + "]"


@dataclass
class Context:
    users: np.ndarray                 # active users
    user_weight: np.ndarray
    primary_host: dict
    familiar: dict                    # user -> (hosts array, weights)
    host_users: dict                  # host -> users who logged on there
    host_pop: tuple                   # (hosts, weights)
    profiles: dict                    # user -> 168-bin hour-of-week distribution
    global_profile: np.ndarray
    donors: dict                      # kind -> DataFrame
    sd_pairs: dict                    # src host -> {dst host: count} reached from it (history)
    user_donors: dict                 # (user, remote) -> row indices into donors["auth_user"]
    by_host: dict                     # kind -> {host: row indices into donors[kind]} (same-host replay)
    start_times: np.ndarray           # real event times in the donor window (chain start sampling)
    user_times: dict                  # user -> sorted real LogOn times in the donor window (timing replay)
    host_times: dict                  # kind -> {host: sorted real event times} (proc: U* starts; flow: src)
    user_proc_times: dict = None      # user -> sorted real process-start times (proc timing replay)

    @classmethod
    def build(cls, lanl: Path, hist_days: tuple[int, int], donor_days: tuple[int, int],
              exclude_hosts: list[str], seed: int = 0, n_donors: int = 300_000) -> "Context":
        c = duckdb.connect()
        c.execute("set enable_progress_bar=false")
        c.execute("set memory_limit='5GB'")                       # spill instead of OOM on long histories
        c.execute(f"set temp_directory='{lanl.parent / 'duckdb_tmp'}'")
        auth_h = _days(lanl / "auth", *hist_days)
        c.execute(f"""create view e as select src_user u, src_host s, dst_host h, time
                      from read_parquet({auth_h}) where src_user like 'U%' and orientation = 'LogOn'""")
        users = c.execute("select u, count(*) n from e group by u having n >= 50").df()
        prim = c.execute("""select u, arg_max(s, n) s from (select u, s, count(*) n from e group by u, s)
                            group by u""").df()
        fam = c.execute("select u, h, count(*) n from e where s <> h group by u, h").df()
        hu = c.execute("select h, list(distinct u) us from e group by h").df()
        pop = c.execute("select h, count(distinct u) n from e where s <> h group by h").df()
        how = c.execute("select u, cast(((time - 1) % 604800) // 3600 as int) b, count(*) n "
                        "from e group by u, b").df()
        excl = set(exclude_hosts)
        prim = prim[~prim.s.isin(excl)]
        users = users[users.u.isin(prim.u)]
        profiles, glob = {}, np.ones(168)
        for u, g in how.groupby("u"):
            v = np.bincount(g.b, weights=g.n, minlength=168) + 0.01   # light smoothing: stay in the user's hours
            glob += v
            profiles[u] = v / v.sum()
        familiar = {u: (g.h.to_numpy(), g.n.to_numpy(float) / g.n.sum()) for u, g in fam.groupby("u")}
        sd = c.execute("select s, h, count(*) n from e where s <> h group by s, h").df()
        sd_pairs = {k: dict(zip(g.h, g.n)) for k, g in sd.groupby("s")}
        # donor pools (real events from the donor window)
        auth_d = _days(lanl / "auth", *donor_days)
        donors = {
            # the users' own LogOn events (history window): replay keeps each user's auth/logon habits
            "auth_user": c.execute(f"""select * exclude (rk) from (select *, (src_host <> dst_host) remote,
                row_number() over (partition by src_user, (src_host <> dst_host) order by hash(time, dst_host, {seed})) rk
                from read_parquet({auth_h}) where src_user like 'U%' and orientation = 'LogOn') where rk <= 30""").df(),
            "auth_remote": c.execute(f"""select * from read_parquet({auth_d}) where src_user like 'U%'
                and orientation = 'LogOn' and src_host <> dst_host using sample {n_donors} rows (reservoir, {seed})""").df(),
            "auth_local": c.execute(f"""select * from read_parquet({auth_d}) where src_user like 'U%'
                and orientation = 'LogOn' and src_host = dst_host using sample {n_donors} rows (reservoir, {seed})""").df(),
            # same-host replay pools: up to 50 real events per host
            "proc": c.execute(f"""select * exclude (rk) from (select *, row_number() over (partition by host
                order by hash(time, process, {seed})) rk from {_src(lanl / 'proc', *donor_days)}
                where action = 'Start' and user like 'U%') where rk <= 50""").df(),
            "flow": c.execute(f"""select * exclude (rk) from (select *, row_number() over (partition by src_host
                order by hash(time, dst_host, {seed})) rk from {_src(lanl / 'flows', *donor_days)})
                where rk <= 50""").df(),
        }
        user_donors = donors["auth_user"].groupby(["src_user", "remote"]).indices
        def grouped_times(src: str, key: str, where: str) -> dict:
            """{key: sorted int64 times} built from two flat numpy fetches (no per-row Python objects)."""
            keys = c.execute(f"select {key} k, count(*) n from {src} where {where} group by k order by k").df()
            if keys.empty:
                return {}
            ts = c.execute(f"select time from {src} where {where} order by {key}, time").fetchnumpy()["time"]
            ts = np.asarray(ts, dtype=np.int64)
            bounds = np.r_[0, np.cumsum(keys.n.to_numpy())]
            return {k: ts[bounds[i]:bounds[i + 1]] for i, k in enumerate(keys.k)}

        user_times = grouped_times(f"read_parquet({auth_d})", "src_user", "src_user like 'U%' and orientation = 'LogOn'")
        host_times = {"proc": grouped_times(_src(lanl / "proc", *donor_days), "host", "action = 'Start' and user like 'U%'"),
                      "flow": grouped_times(_src(lanl / "flows", *donor_days), "src_host", "true")}
        user_proc_times = grouped_times(_src(lanl / "proc", *donor_days), '"user"', "action = 'Start' and user like 'U%'")
        by_host = {"proc": donors["proc"].groupby("host").indices,
                   "flow": donors["flow"].groupby("src_host").indices}
        return cls(users=users.u.to_numpy(), user_weight=np.sqrt(users.n.to_numpy(float)),
                   primary_host=dict(zip(prim.u, prim.s)), familiar=familiar,
                   host_users=dict(zip(hu.h, hu.us)), host_pop=(pop.h.to_numpy(), pop.n.to_numpy(float)),
                   profiles=profiles, global_profile=glob / glob.sum(), donors=donors,
                   sd_pairs=sd_pairs, user_donors=user_donors, by_host=by_host, user_times=user_times, host_times=host_times, user_proc_times=user_proc_times, start_times=donors["auth_remote"].time.to_numpy())


def _src(d: Path, a: int, b: int) -> str:
    """FROM-clause for days a..b; an empty relation with the right schema if no day has data."""
    days = _days(d, a, b)
    return f"read_parquet({days})" if days != "[]" else f"(select * from '{d}/day=01.parquet' limit 0)"


def _pick(rng, arr, w=None):
    if w is not None:
        w = w / w.sum()
    return arr[int(rng.choice(len(arr), p=w))]


def replay_time(ctx: Context, user: str, target: int, rng: np.random.Generator, window_h: int = 24,
                kind: str = "auth", host: str | None = None) -> int | None:
    """Time of a real activity of ``user`` within +-window_h of target (plus <=60 s jitter).

    The attacker acts when the real user is active, so the injected link inherits the user's contemporaneous
    rhythm (weekdays, holidays, shifts) instead of a profile learned from earlier weeks.
    """
    if kind == "proc":
        return _proc_time(ctx, user, host, target, rng, window_h)
    ts = ctx.user_times.get(user) if kind == "auth" else ctx.host_times[kind].get(host)
    # flows: collection coverage varies by host and day, so a flow is only emitted when the host's flows were
    # actually being recorded near the target time; otherwise the step is "unobserved" (returns None)
    widths = (window_h,) if kind == "flow" else (window_h, 3 * window_h, 7 * window_h)
    if kind == "flow" and ts is None:
        return None
    if ts is not None:
        for w in widths:
            lo, hi = np.searchsorted(ts, [target - w * HOUR, target + w * HOUR])
            if hi > lo:
                return int(ts[int(rng.integers(lo, hi))] + rng.integers(-60, 61))
        if kind == "flow":
            return None
    return sample_time_near(target, ctx.profiles.get(user, ctx.global_profile), rng, window_h=window_h)


def _proc_time(ctx: Context, user: str, host: str, target: int, rng: np.random.Generator, window_h: int,
               near_s: int = 3600) -> int:
    """Process start at the time of one of the account's own real process starts (any host).

    v1 replayed the host's process times and v2 the account's LogOn times; both put injected starts outside
    the account's process bursts (realism AUC on account activity +-1 h: 0.67-0.68) and at hours atypical for
    the account (inflated s_time). Candidates are the account's real process-start times within +-window_h
    (widened up to 7x), preferring moments when ``host`` also has a real process start within +-1 h; the
    account's LogOn times are the fallback.
    """
    ut = (ctx.user_proc_times or {}).get(user)
    if ut is None or not len(ut):
        ut = ctx.user_times.get(user)
    ht = ctx.host_times["proc"].get(host)
    if ut is not None:
        for w in (window_h, 3 * window_h, 7 * window_h):
            lo, hi = np.searchsorted(ut, [target - w * HOUR, target + w * HOUR])
            if hi > lo:
                cand = ut[lo:hi]
                if ht is not None and len(ht):
                    j = np.searchsorted(ht, cand)
                    dprev = np.abs(cand - ht[np.clip(j - 1, 0, len(ht) - 1)])
                    dnext = np.abs(ht[np.clip(j, 0, len(ht) - 1)] - cand)
                    both = cand[np.minimum(dprev, dnext) <= near_s]
                    if len(both):
                        cand = both
                return int(cand[int(rng.integers(len(cand)))] + rng.integers(-60, 61))
    if ht is not None:
        lo, hi = np.searchsorted(ht, [target - window_h * HOUR, target + window_h * HOUR])
        if hi > lo:
            return int(ht[int(rng.integers(lo, hi))] + rng.integers(-60, 61))
    return sample_time_near(target, ctx.profiles.get(user, ctx.global_profile), rng, window_h=window_h)


def _familiar_from(ctx: Context, user: str, src: str, exclude: set[str]):
    """Hosts the user has used before that are also reached from ``src`` by someone (familiar edge)."""
    hosts, w = ctx.familiar.get(user, (np.array([]), np.array([])))
    reach = ctx.sd_pairs.get(src, {})
    ok = np.array([h in reach and h not in exclude for h in hosts], dtype=bool) if len(hosts) else np.array([], bool)
    sd_w = np.array([reach[h] for h in hosts[ok]], dtype=float)
    return hosts[ok], w[ok] * sd_w        # common for the user AND common from this source host


def _allowed_users(ctx: Context, exclude_users: frozenset):
    """Users (and sampling weights) not in ``exclude_users``; cached per exclusion set (string isin is slow)."""
    if not exclude_users:
        return ctx.users, ctx.user_weight
    cache = ctx.__dict__.setdefault("_allowed_cache", {})
    key = id(exclude_users)
    if key not in cache:
        m = np.fromiter((u not in exclude_users for u in ctx.users), bool, len(ctx.users))
        cache[key] = (exclude_users, ctx.users[m], ctx.user_weight[m])   # keep a ref so id() stays valid
    return cache[key][1:]


def generate_chain(ctx: Context, tpl: Template, length: int, start: int, gap_h: float,
                   familiar_prob: float, rng: np.random.Generator, exclude_hosts: set[str],
                   exclude_users: frozenset = frozenset(), is_decoy: bool = False,
                   observed_kinds: tuple = ("auth", "proc", "flow"), capped: set | None = None):
    """One chain. ``is_decoy``: a partial chain (random proper prefix) that never completes - a hard negative."""
    steps = tpl.window(length, rng)
    if is_decoy:
        steps = steps[: int(rng.integers(1, length))]
    ok_users, ok_w = _allowed_users(ctx, exclude_users)
    capped = capped if capped is not None else set()   # users already in max_chains_per_user chains
    for _ in range(50):
        user = _pick(rng, ok_users, ok_w)
        if ctx.primary_host[user] not in exclude_hosts and user not in capped:
            break
    host = ctx.primary_host[user]
    chain_id = f"{int(rng.integers(0, 2**48)):012x}"
    t, links, rows = start, [], {"auth": [], "proc": [], "flow": []}
    for i, step in enumerate(steps):
        roles = default_constraints(step["technique"])
        nu = user
        if "switch_user" in roles:
            cands = [x for x in ctx.host_users.get(host, [])
                     if x != user and x in ctx.primary_host and x not in exclude_users and x not in capped]
            nu = cands[int(rng.integers(len(cands)))] if cands else _pick(rng, ok_users, ok_w)
        kind = step["event_kind"]
        excl = exclude_hosts | {host}
        fh, fw = _familiar_from(ctx, nu, host, excl)
        if "move" in roles and not (len(fh) and rng.random() < familiar_prob):
            # move to a host the user never used, by popularity
            ph, pw = ctx.host_pop
            if "_host_pos" not in ctx.__dict__:       # host -> index in host_pop, built once
                ctx._host_pos = {h: i for i, h in enumerate(ph.tolist())}
            pos = ctx._host_pos
            mask = np.ones(len(ph), bool)
            bad = set(ctx.familiar.get(nu, (np.array([]),))[0].tolist()) | excl
            mask[[pos[h] for h in bad if h in pos]] = False
            dst = _pick(rng, ph[mask], pw[mask])
        elif len(fh) and (kind != "proc"):
            dst = _pick(rng, fh, fw)            # familiar edge (move, or valid-account use of a usual server)
        else:
            dst = host
        # kinds outside ``observed_kinds`` are never emitted (e.g. LANL flows stop after day 30, so flows are
        # unobserved in every split to avoid a train/test modality asymmetry)
        tt = replay_time(ctx, nu, t, rng, kind=kind, host=host) if kind in observed_kinds else None
        observed = tt is not None
        if not observed:                                 # step happened, telemetry missed it
            tt, ev = int(t), None
        elif kind == "auth":
            own = ctx.user_donors.get((nu, dst != host))
            if own is not None:                          # the user's own habitual event
                ev = ctx.donors["auth_user"].iloc[int(rng.choice(own))][AUTH_COLS].to_dict()
            else:
                pool = ctx.donors["auth_remote" if dst != host else "auth_local"]
                ev = pool.iloc[int(rng.integers(len(pool)))][AUTH_COLS].to_dict()
            same = ev["src_user"] == ev["dst_user"]      # keep the donor's identity-switch pattern
            ev.update(time=tt, src_user=nu, dst_user=nu if same else ev["dst_user"], src_host=host, dst_host=dst)
        elif kind == "proc":
            idx = ctx.by_host["proc"].get(host)          # replay a process that really ran on this host
            pool = ctx.donors["proc"]
            ev = pool.iloc[int(rng.choice(idx)) if idx is not None else int(rng.integers(len(pool)))].to_dict()
            ev.update(time=tt, user=nu, host=host)
        else:
            idx = ctx.by_host["flow"].get(host)          # replay a real flow from this host
            pool = ctx.donors["flow"]
            cand = pool.iloc[idx] if idx is not None else pool
            to_dst = cand[cand.dst_host == dst] if dst != host else cand.iloc[0:0]
            ev = (to_dst if len(to_dst) else cand).iloc[int(rng.integers(len(to_dst) or len(cand)))].to_dict()
            ev.update(time=tt, src_host=host)
            if dst != host:
                ev["dst_host"] = dst
        if ev is not None:
            rows[kind].append(ev)
        links.append({"idx": i, "t": int(tt), "technique_id": step["technique"], "kind": kind, "observed": observed,
                      "user": nu, "src": host, "dst": dst, "familiar": bool(dst in set(fh)),
                      "source": step.get("source")})
        user = nu
        if "move" in roles:
            host = dst
        t = int(tt + gap_h * HOUR * rng.uniform(0.5, 1.5))
    links.sort(key=lambda l: l["t"])
    meta = {"chain_id": chain_id, "template_id": tpl.id, "length": len(links), "template_window": length,
            "is_decoy": is_decoy, "gap_hours": gap_h,
            "familiar_prob": familiar_prob, "start": links[0]["t"], "end": links[-1]["t"],
            "n_users": len({l["user"] for l in links}),
            "n_hosts": len({l["src"] for l in links} | {l["dst"] for l in links}), "links": links}
    return meta, rows


def generate(ctx: Context, templates: list[Template], n_chains: int, window: tuple[int, int],
             lengths, gaps_h, familiar_probs, seed: int, exclude_hosts: set[str],
             exclude_users: frozenset = frozenset(), decoy_ratio: float = 0.0, split: str = "",
             observed_kinds: tuple = ("auth", "proc", "flow"), max_chains_per_user: int | None = None):
    """``n_chains`` full chains plus ``decoy_ratio * n_chains`` decoys inside ``window`` (days, inclusive).

    Length x gap combinations whose expected span exceeds the window are skipped; chains whose realized
    links leave the window are rejected. ``max_chains_per_user`` caps how many chains a user may appear in
    (activity-weighted sampling otherwise puts one hyperactive account into ~5% of all chains).
    """
    rng = np.random.default_rng(seed)
    t_lo, t_hi = (window[0] - 1) * DAY + 1, window[1] * DAY
    chains, rows = [], {"auth": [], "proc": [], "flow": []}
    n_total = n_chains + int(round(decoy_ratio * n_chains))
    combos = [(L, g) for L in lengths for g in gaps_h if g * (L - 1) * HOUR <= 0.9 * (t_hi - t_lo)]
    if not combos:
        raise ValueError(f"no length x gap combination fits window {window}")
    n_full = tries = 0
    per_user, capped = {}, set()
    while len(chains) < n_total and tries < n_total * 30:
        tries += 1
        decoy = n_full >= n_chains                    # full chains first, then decoys
        L, g = combos[int(rng.integers(len(combos)))]
        fp = float(rng.choice(familiar_probs))
        cands = [t for t in templates if len(t.steps) >= L]
        if not cands:
            continue
        tpl = cands[int(rng.integers(len(cands)))]
        span = g * (L - 1) * HOUR
        st = ctx.start_times[(ctx.start_times >= t_lo + 12 * HOUR) & (ctx.start_times <= t_hi - span)]
        if not len(st):
            continue
        start = int(rng.choice(st))                   # follows the real temporal distribution
        meta, r = generate_chain(ctx, tpl, L, start, g, fp, rng, exclude_hosts, exclude_users, is_decoy=decoy,
                                 observed_kinds=observed_kinds, capped=capped)
        if meta["start"] < t_lo or meta["end"] > t_hi:
            continue
        meta["split"] = split
        for u in {l["user"] for l in meta["links"]}:
            per_user[u] = per_user.get(u, 0) + 1
            if max_chains_per_user and per_user[u] >= max_chains_per_user:
                capped.add(u)
        chains.append(meta)
        n_full += not decoy
        for k in rows:
            for ev in r[k]:
                ev["chain_id"] = meta["chain_id"]
            rows[k] += r[k]
    return chains, {k: pd.DataFrame(v) for k, v in rows.items()}


PROC_COLS = ["time", "user", "host", "process", "action"]
STREAM_COLS = {"auth": AUTH_COLS, "proc": PROC_COLS}


def write_injected(lanl: Path, out: Path, inj_rows: pd.DataFrame, max_day: int = 58, kind: str = "auth") -> None:
    """Real ``kind`` stream + injected events, one parquet per day (unchanged days symlinked)."""
    cols = STREAM_COLS[kind]
    d = out / kind
    d.mkdir(parents=True, exist_ok=True)
    inj = inj_rows.assign(day=(inj_rows.time - 1) // DAY + 1)
    c = duckdb.connect()
    c.execute("set enable_progress_bar=false")
    for day in range(1, max_day + 1):
        dst, src = d / f"day={day:02d}.parquet", (lanl / kind / f"day={day:02d}.parquet").resolve()
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        part = inj[inj.day == day][cols]
        if part.empty:
            os.symlink(src, dst)
            continue
        c.register("inj", part)
        c.execute(f"""copy (select * from (select * from '{src}' union all
                       select {', '.join(f'inj."{x}"' for x in cols)} from inj) order by time)
                      to '{dst}' (format parquet, compression zstd)""")
        c.unregister("inj")


def save(out: Path, chains: list[dict], rows: dict[str, pd.DataFrame], config: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "chains.jsonl", "w") as f:
        for ch in chains:
            f.write(json.dumps(ch) + "\n")
    for k, df in rows.items():
        if not df.empty:
            df.to_parquet(out / f"injected_{k}.parquet", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
