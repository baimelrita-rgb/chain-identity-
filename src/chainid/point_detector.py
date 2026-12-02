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
select row_number() over (order by time) - 1 + {offset} as eid,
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
    def __init__(self, auth_dir: str | Path, out_dir: str | Path, db: str = ":memory:", alpha: float = ALPHA):
        self.auth_dir, self.out_dir = Path(auth_dir), Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.alpha = alpha
        self.con = duckdb.connect(db)
        self.con.execute("set preserve_insertion_order=false")
        self.con.execute("set enable_progress_bar=false")
        self.offset = 0
        for k, (g, v) in KEYS.items():
            self.con.execute(f"create table if not exists h_{k}_gx as select {_cols(g + v)}, 0::bigint n "
                             f"from ({EVENTS_SQL.format(offset=0, path=self._path(1))}) limit 0")
            self.con.execute(f"create table if not exists h_{k}_g as select {_cols(g)}, 0::bigint n "
                             f"from ({EVENTS_SQL.format(offset=0, path=self._path(1))}) limit 0")
            self.con.execute(f"create table if not exists h_{k}_x as select {_cols(v)}, 0::bigint n "
                             f"from ({EVENTS_SQL.format(offset=0, path=self._path(1))}) limit 0")
        self.con.execute("create table if not exists h_total (n bigint, k_host bigint, k_ctx bigint, k_how bigint)")

    def _path(self, day: int) -> Path:
        return self.auth_dir / f"day={day:02d}.parquet"

    def _component(self, k: str) -> str:
        """SQL expression set for one component, joined against history tables."""
        g, v = KEYS[k]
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
        c.execute(f"create or replace temp table ev as {EVENTS_SQL.format(offset=self.offset, path=self._path(day))}")
        n_ev = c.execute("select count(*) from ev").fetchone()[0]
        self.offset += n_ev
        tot = c.execute("select coalesce(sum(n),0) from h_total").fetchone()[0]
        k_host = c.execute("select count(*) from h_uh_x").fetchone()[0] + 1
        k_ctx = c.execute("select count(*) from h_ctx_x").fetchone()[0] + 1
        k_how = 168
        kcard = {"uh": k_host, "sd": k_host, "ctx": k_ctx, "tim": k_how}
        a = self.alpha
        for k, (g, v) in KEYS.items():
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
        # fan-out: new user->host edges reached earlier the same day
        c.execute("""
        create or replace temp table s_fan as
        select eid, ln(1 + coalesce(sum(new_edge) over (partition by src_user order by time, eid
                                     rows between unbounded preceding and 1 preceding), 0)) as s_fan
        from (select ev.eid, ev.src_user, ev.time, (u.n_gx = 0)::int as new_edge from ev join s_uh u using (eid))""")
        out = self.out_dir / f"day={day:02d}.parquet"
        c.execute(f"""
        copy (select ev.eid, ev.time, ev.src_user, ev.dst_user, ev.src_host, ev.dst_host, ev.auth_type,
                     ev.logon_type, ev.outcome, ev.cred_switch, ev.remote,
                     s_uh, s_sd, s_ctx, s_tim as s_time, s_fan,
                     s_uh + s_sd + s_ctx + s_tim + s_fan as score
              from ev join s_uh using (eid) join s_sd using (eid) join s_ctx using (eid)
                      join s_tim using (eid) join s_fan using (eid)
              order by eid)
        to '{out}' (format parquet, compression zstd)""")
        self._update_history()
        return {"day": day, "events": n_ev, "seconds": round(time.time() - t0, 1)}

    def _update_history(self):
        c = self.con
        for k, (g, v) in KEYS.items():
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
