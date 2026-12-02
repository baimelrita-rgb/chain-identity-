"""Build heterogeneous temporal graph snapshots (PyG HeteroData) from processed LANL events.

Node types: user, host, process, resource, group. Edge types:
  (user, authenticate, host), (user, execute, process), (host, execute, process),
  (user, access, resource), (user, member_of, group), (user, privilege_change, user)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lanl import is_machine_account, strip_domain

EDGE_TYPES = [
    ("user", "authenticate", "host"),
    ("user", "execute", "process"),
    ("host", "execute", "process"),
    ("user", "access", "resource"),
    ("user", "member_of", "group"),
    ("user", "privilege_change", "user"),
]


class Vocab:
    """Stable string->int ids per node type (inductive: new ids are appended, never reassigned)."""

    def __init__(self):
        self.maps: dict[str, dict[str, int]] = {}

    def ids(self, ntype: str, names: pd.Series) -> np.ndarray:
        m = self.maps.setdefault(ntype, {})
        return np.fromiter((m.setdefault(n, len(m)) for n in names), dtype=np.int64, count=len(names))

    def size(self, ntype: str) -> int:
        return len(self.maps.get(ntype, {}))


def auth_edges(auth: pd.DataFrame, vocab: Vocab) -> dict:
    a = auth[auth["src_host"] != "?"]
    src = vocab.ids("user", strip_domain(a["src_user"]))
    dst = vocab.ids("host", a["dst_host"].astype(str))
    attrs = np.stack([
        a["time"].to_numpy(),
        (a["auth_type"] == "NTLM").to_numpy(),
        (a["logon_type"] == "Network").to_numpy(),
        (a["outcome"] == "Success").to_numpy(),
        (a["src_user"] != a["dst_user"]).to_numpy(),   # credential switch
    ], axis=1).astype(np.float32)
    out = {("user", "authenticate", "host"): (np.stack([src, dst]), attrs)}
    # privilege change proxy: authenticating as a *different* human identity (credential switch)
    pc = a[(a["src_user"] != a["dst_user"]) & ~is_machine_account(a["dst_user"])]
    if len(pc):
        s = vocab.ids("user", strip_domain(pc["src_user"]))
        d = vocab.ids("user", strip_domain(pc["dst_user"]))
        out[("user", "privilege_change", "user")] = (np.stack([s, d]), pc[["time"]].to_numpy(np.float32))
    return out


def proc_edges(proc: pd.DataFrame, vocab: Vocab) -> dict:
    p = proc[proc["action"] == "Start"]
    u = vocab.ids("user", strip_domain(p["user"]))
    h = vocab.ids("host", p["host"].astype(str))
    pr = vocab.ids("process", p["process"].astype(str))
    t = p[["time"]].to_numpy(np.float32)
    return {("user", "execute", "process"): (np.stack([u, pr]), t),
            ("host", "execute", "process"): (np.stack([h, pr]), t)}


def snapshots(auth: pd.DataFrame, proc: pd.DataFrame, vocab: Vocab, seconds: int = 3600):
    """Yield (window_start, HeteroData) per time window. Requires torch + torch_geometric."""
    import torch
    from torch_geometric.data import HeteroData

    auth = auth.assign(w=auth["time"] // seconds)
    proc = proc.assign(w=proc["time"] // seconds)
    for w in sorted(set(auth["w"]) | set(proc["w"])):
        edges = {}
        edges.update(auth_edges(auth[auth["w"] == w], vocab))
        edges.update(proc_edges(proc[proc["w"] == w], vocab))
        data = HeteroData()
        for ntype in ("user", "host", "process"):
            data[ntype].num_nodes = vocab.size(ntype)
        for et, (ei, attr) in edges.items():
            data[et].edge_index = torch.from_numpy(ei)
            data[et].edge_attr = torch.from_numpy(attr)
        yield int(w * seconds), data
