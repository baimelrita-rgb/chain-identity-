"""Bayesian rarity point detector for LANL authentication events (unsupervised, causal).

Scope: user-initiated LogOn events (src_user 'U*', orientation 'LogOn').

For every event the detector computes smoothed conditional probabilities from *history only*:
all previous days plus earlier events of the same day (window functions), so no event sees the future.

Components (each a negative log-probability, Dirichlet-smoothed toward a global prior):
  s_uh   -log p(dst_host | src_user)                  prior: global dst_host popularity
  s_sd   -log p(dst_host | src_host)                  prior: global dst_host popularity
  s_ctx  -log p(auth_type, logon_type, cred_switch, remote | src_user)   prior: global context frequency
  s_time -log p(hour_of_week | src_user)              prior: global hour-of-week frequency
  s_fan  log(1 + #new dst hosts the user reached earlier the same day)

score = s_uh + s_sd + s_ctx + s_time + s_fan   (naive-Bayes style sum; the components are kept so the
accumulation model can later re-weight / calibrate them into log-likelihood ratios).

Smoothing: p(x | g) = (n_gx + alpha * p0(x)) / (n_g + alpha),  p0(x) = (n_x + 1) / (N + K).
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb

ALPHA = 10.0

# key name -> (group columns, value columns)
KEYS = {
    "uh": (["src_user"], ["dst_host"]),
    "sd": (["src_host"], ["dst_host"]),
    "ctx": (["src_user"], ["auth_type", "logon_type", "cred_switch", "remote"]),
    "tim": (["src_user"], ["how"]),
}

EVENTS_SQL = """
select row_number() over (order by time, src_user, src_host, dst_host, dst_user, auth_type, logon_type,
                                   outcome) - 1 + {offset} as eid,   -- deterministic tie order
       time, src_user, dst_user, src_host, dst_host, auth_type, logon_type, outcome,
       (src_user <> dst_user) as cred_switch,
       (src_host <> dst_host) as remote,
       cast(((time - 1) % 604800) // 3600 as integer) as how
from '{path}'
where src_user like 'U%' and orientation = 'LogOn'
"""


def _cols(c):
    return ", ".join(c)


class RarityDetector:
    """Auth LogOn detector (see module docstring). Subclasses change the event set and the components
    through the class attributes below (``ProcRarityDetector``)."""

    EVENTS_SQL = EVENTS_SQL
    KEYS = KEYS
    FIXED_CARD = {"tim": 168}            # value-domain size; other keys use #distinct values seen + 1
    USE_FAN = True                       # auth-only: new user->host edges earlier the same day
    PASS_COLS = ["src_user", "dst_user", "src_host", "dst_host", "auth_type", "logon_type", "outcome",
                 "cred_switch", "remote"]
    OUT_NAMES = {"uh": "s_uh", "sd": "s_sd", "ctx": "s_ctx", "tim": "s_time"}

    def __init__(self, auth_dir: str | Path, out_dir: str | Path, db: str = ":memory:", alpha: float = ALPHA):
        self.auth_dir, self.out_dir = Path(auth_dir), Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.alpha = alpha
        self.con = duckdb.connect(db)
        self.con.execute("set preserve_insertion_order=false")
        self.con.execute("set enable_progress_bar=false")
        self.offset = 0
        first = min(self.auth_dir.glob("day=*.parquet"))           # schema source (day 1 unless missing)
        ev0 = self.EVENTS_SQL.format(offset=0, path=first)
        for k, (g, v) in self.KEYS.items():
            self.con.execute(f"create table if not exists h_{k}_gx as select {_cols(g + v)}, 0::bigint n "
                             f"from ({ev0}) limit 0")
            self.con.execute(f"create table if not exists h_{k}_g as select {_cols(g)}, 0::bigint n "
                             f"from ({ev0}) limit 0")
            self.con.execute(f"create table if not exists h_{k}_x as select {_cols(v)}, 0::bigint n "
                             f"from ({ev0}) limit 0")
        self.con.execute("create table if not exists h_total (n bigint, k_host bigint, k_ctx bigint, k_how bigint)")

    def _path(self, day: int) -> Path:
        return self.auth_dir / f"day={day:02d}.parquet"

    def _component(self, k: str) -> str:
        """SQL expression set for one component, joined against history tables."""
        g, v = self.KEYS[k]
        part_gx = ", ".join(f"ev.{x}" for x in g + v)
        part_g = ", ".join(f"ev.{x}" for x in g)
        return f"""
        coalesce(hgx.n, 0) + count(*) over (partition by {part_gx} order by ev.time, ev.eid
                                            rows between unbounded preceding and 1 preceding) as n_gx,
        coalesce(hg.n, 0) + count(*) over (partition by {part_g} order by ev.time, ev.eid
                                           rows between unbounded preceding and 1 preceding) as n_g,
        coalesce(hx.n, 0) as n_x"""

    def score_day(self, day: int) -> dict:
        t0 = time.time()
        c = self.con
        c.execute(f"create or replace temp table ev as {self.EVENTS_SQL.format(offset=self.offset, path=self._path(day))}")
        n_ev = c.execute("select count(*) from ev").fetchone()[0]
        self.offset += n_ev
        tot = c.execute("select coalesce(sum(n),0) from h_total").fetchone()[0]
        kcard = {k: self.FIXED_CARD.get(k) or c.execute(f"select count(*) from h_{k}_x").fetchone()[0] + 1
                 for k in self.KEYS}
        a = self.alpha
        for k, (g, v) in self.KEYS.items():
            jg = " and ".join(f"ev.{x} is not distinct from hg.{x}" for x in g)
            jgx = " and ".join(f"ev.{x} is not distinct from hgx.{x}" for x in g + v)
            jx = " and ".join(f"ev.{x} is not distinct from hx.{x}" for x in v)
            c.execute(f"""
            create or replace temp table s_{k} as
            select eid, -ln((n_gx + {a} * (n_x + 1.0) / ({tot} + {kcard[k]})) / (n_g + {a})) as s_{k},
                   n_gx
            from (select ev.eid, {self._component(k)}
                  from ev
                  left join h_{k}_gx hgx on {jgx}
                  left join h_{k}_g hg on {jg}
                  left join h_{k}_x hx on {jx})""")
        comps = [f"s_{k} as {self.OUT_NAMES[k]}" for k in self.KEYS]
        terms = [f"s_{k}" for k in self.KEYS]
        joins = " ".join(f"join s_{k} using (eid)" for k in self.KEYS)
        if self.USE_FAN:
            # fan-out: new user->host edges reached earlier the same day
            c.execute("""
            create or replace temp table s_fan as
            select eid, ln(1 + coalesce(sum(new_edge) over (partition by src_user order by time, eid
                                         rows between unbounded preceding and 1 preceding), 0)) as s_fan
            from (select ev.eid, ev.src_user, ev.time, (u.n_gx = 0)::int as new_edge from ev join s_uh u using (eid))""")
            comps.append("s_fan")
            terms.append("s_fan")
            joins += " join s_fan using (eid)"
        out = self.out_dir / f"day={day:02d}.parquet"
        c.execute(f"""
        copy (select ev.eid, ev.time, {', '.join(f'ev.{x}' for x in self.PASS_COLS)},
                     {', '.join(comps)}, {' + '.join(terms)} as score
              from ev {joins}
              order by eid)
        to '{out}' (format parquet, compression zstd)""")
        self._update_history()
        return {"day": day, "events": n_ev, "seconds": round(time.time() - t0, 1)}

    def _update_history(self):
        c = self.con
        for k, (g, v) in self.KEYS.items():
            for suffix, cols in (("gx", g + v), ("g", g), ("x", v)):
                cl = _cols(cols)
                c.execute(f"""create or replace table h_{k}_{suffix} as
                    select {cl}, sum(n)::bigint n from (
                        select {cl}, n from h_{k}_{suffix}
                        union all select {cl}, count(*) n from ev group by all)
                    group by all""")
        c.execute("insert into h_total select count(*), 0, 0, 0 from ev")

    def run(self, first_day: int, last_day: int, log=print):
        for d in range(first_day, last_day + 1):
            log(self.score_day(d))


PROC_EVENTS_SQL = """
select row_number() over (order by time, "user", host, process) - 1 + {offset} as eid,
       time, "user", host, process,
       cast(((time - 1) % 604800) // 3600 as integer) as how
from '{path}'
where action = 'Start' and "user" like 'U%'
"""


class ProcRarityDetector(RarityDetector):
    """Process-start detector for user processes (proc events, action 'Start', user 'U*'). Same causal
    Dirichlet-smoothed rarity, components:
      s_hp   -log p(process | host)      a process that never runs on this host
      s_up   -log p(process | user)      a process this user never starts
      s_uh   -log p(host | user)         the user runs processes on an unusual host
      s_time -log p(hour_of_week | user)
    """

    EVENTS_SQL = PROC_EVENTS_SQL
    KEYS = {
        "hp": (["host"], ["process"]),
        "up": (['"user"'], ["process"]),
        "uh": (['"user"'], ["host"]),
        "tim": (['"user"'], ["how"]),
    }
    USE_FAN = False
    PASS_COLS = ['"user"', "host", "process"]
    OUT_NAMES = {"hp": "s_hp", "up": "s_up", "uh": "s_uh", "tim": "s_time"}
