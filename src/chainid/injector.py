"""Replay-based chain injector (paper plan section 4).

Principles enforced here:
  * No synthetic events: every injected link is a copy of a *real* LANL event of the same kind,
    re-attributed to the chain's user/hosts (field distributions stay real).
  * Timing: hour-of-day and weekday are sampled from the chosen user's own activity profile.
  * Signal strength: the donor event is chosen so that its point-detector score lies at the requested
    percentile of the normal score distribution (sub-threshold by construction).
  * Templates must be 'derived' (auto-projected from a CTID Attack Flow, every step sourced) or 'verified'
    (derived + human-checked); hand-written 'draft' templates are refused unless ``allow_drafts`` is set.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HOUR = 3600
DAY = 86_400


@dataclass
class Template:
    id: str
    name: str
    steps: list[dict]
    status: str = "draft"

    @classmethod
    def load(cls, path: str | Path) -> "Template":
        d = yaml.safe_load(Path(path).read_text())
        return cls(id=d["id"], name=d["name"], steps=d["steps"], status=d.get("status", "draft"))

    @property
    def verified(self) -> bool:
        return self.status in ("derived", "verified") and all(
            s.get("source") not in (None, "TODO") for s in self.steps)

    def window(self, length: int, rng: np.random.Generator) -> list[dict]:
        """A contiguous sub-sequence of ``length`` steps (keeps the documented order)."""
        if length > len(self.steps):
            raise ValueError(f"template {self.id} has {len(self.steps)} steps < {length}")
        start = int(rng.integers(0, len(self.steps) - length + 1))
        return self.steps[start:start + length]


# How a technique re-attributes the replayed event, when the template gives no explicit constraints.
#   move: the event goes from the current host to a new host (lateral movement)
#   switch_user: the chain continues under another identity (credential use / privilege change)
ROLE = {
    "T1021": {"move"}, "T1570": {"move"},
    "T1550": {"move", "switch_user"}, "T1558": {"switch_user"},
    "T1136": {"switch_user"}, "T1098": {"switch_user"}, "T1484": {"switch_user"},
}


def default_constraints(technique: str) -> set[str]:
    return ROLE.get(technique.split(".")[0], set())


@dataclass
class ChainSpec:
    template: Template
    start_time: int
    gap_hours: float
    signal_pct: float
    users: list[str]
    hosts: list[str]
    seed: int
    is_decoy: bool = False
    length: int | None = None          # None = full template
    chain_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


def user_time_profile(auth: pd.DataFrame, user: str) -> np.ndarray:
    """Empirical distribution over hour-of-week (168 bins) for one user, with add-one smoothing."""
    t = auth.loc[auth["src_user"] == user, "time"].to_numpy()
    hist = np.bincount(((t % (7 * DAY)) // HOUR).astype(int), minlength=168).astype(float) + 1.0
    return hist / hist.sum()


def sample_time_near(target: int, profile: np.ndarray, rng: np.random.Generator, window_h: int = 12) -> int:
    """Pick a timestamp within +-window_h of target, weighted by the user's hour-of-week profile."""
    base = target - window_h * HOUR
    cand_hours = np.arange(2 * window_h + 1)
    how = ((base // HOUR + cand_hours) % 168).astype(int)
    w = profile[how] / profile[how].sum()
    h = rng.choice(cand_hours, p=w)
    return int(base + h * HOUR + rng.integers(0, HOUR))


def pick_donor(pool: pd.DataFrame, scores: np.ndarray, signal_pct: float,
               rng: np.random.Generator, tol: float = 2.5) -> pd.Series:
    """Pick a real event whose point-detector score is near the requested percentile."""
    lo, hi = np.percentile(scores, [max(0, signal_pct - tol), min(100, signal_pct + tol)])
    idx = np.flatnonzero((scores >= lo) & (scores <= hi))
    if idx.size == 0:
        idx = np.array([int(np.argmin(np.abs(scores - np.percentile(scores, signal_pct))))])
    return pool.iloc[int(rng.choice(idx))].copy()


def inject_chain(spec: ChainSpec, pools: dict[str, pd.DataFrame], scores: dict[str, np.ndarray],
                 profile: np.ndarray, allow_drafts: bool = False) -> tuple[pd.DataFrame, dict]:
    if not (spec.template.verified or allow_drafts):
        raise ValueError(f"template {spec.template.id} is not verified (missing sources)")
    rng = np.random.default_rng(spec.seed)
    steps = spec.template.window(spec.length or len(spec.template.steps), rng)
    if spec.is_decoy:  # partial chain that never completes
        steps = steps[: max(1, int(rng.integers(1, len(steps))))]
    rows, links = [], []
    t = spec.start_time
    users, hosts = iter(spec.users[1:]), iter(spec.hosts[1:])
    cur_user, cur_host = spec.users[0], spec.hosts[0]
    for i, step in enumerate(steps):
        kind = step["event_kind"]
        roles = default_constraints(step["technique"]) | set(step.get("constraints", {}).get("roles", []))
        ev = pick_donor(pools[kind], scores[kind], spec.signal_pct, rng)
        user = next(users, cur_user) if "switch_user" in roles else cur_user
        dst = next(hosts, cur_host) if "move" in roles else cur_host
        if kind == "auth":
            ev["src_user"] = ev["dst_user"] = user
            ev["src_host"], ev["dst_host"] = cur_host, dst
        elif kind == "proc":
            ev["user"], ev["host"] = user, cur_host
        elif kind == "flow":
            ev["src_host"] = cur_host
            if "move" in roles:
                ev["dst_host"] = dst
        ev["time"] = sample_time_near(t, profile, rng)
        ev["kind"] = kind
        ev["event_id"] = f"{spec.chain_id}-{i}"
        rows.append(ev)
        links.append({"idx": i, "event_id": ev["event_id"], "t": int(ev["time"]),
                      "technique_id": step["technique"], "kind": kind,
                      "user": user, "src": cur_host, "dst": dst, "source": step.get("source")})
        cur_user, cur_host = user, dst
        t = int(ev["time"] + spec.gap_hours * HOUR * rng.uniform(0.5, 1.5))
    # sampling around the target can reorder links when gaps are short: enforce order
    links.sort(key=lambda l: l["t"])
    meta = {"chain_id": spec.chain_id, "template_id": spec.template.id, "seed": spec.seed,
            "length": len(links), "gap_hours": spec.gap_hours, "signal_pct": spec.signal_pct,
            "n_users": len({l["user"] for l in links}), "n_hosts": len({l["src"] for l in links} | {l["dst"] for l in links}),
            "is_decoy": spec.is_decoy, "links": links}
    return pd.DataFrame(rows), meta
