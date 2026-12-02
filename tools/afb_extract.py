"""Derive LANL-representable chain templates from CTID Attack Flow (.afb) files.

A template is the *projection* of a documented attack flow onto the techniques LANL can observe:
the order of the flow is kept, steps LANL cannot see (phishing, exploitation, encryption...) are dropped,
and every kept step keeps a reference to the flow action it came from (flow file + action instance id).

Usage:
    python tools/afb_extract.py <attack-flow/corpus dir> <out templates dir> [--min-steps 3]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import yaml

# technique prefix -> (LANL event kind, edge semantics). Longest prefix wins.
LANL_MAP = {
    "T1078": ("auth", "valid account logon"),
    "T1550.002": ("auth", "NTLM logon with alternate credential"),
    "T1550.003": ("auth", "Kerberos logon with alternate credential"),
    "T1550": ("auth", "alternate authentication material"),
    "T1021": ("auth", "remote service logon (Network/RemoteInteractive)"),
    "T1558": ("auth", "Kerberos ticket request"),
    "T1110": ("auth", "repeated failed logons"),
    "T1136": ("auth", "first logon of a new account (privilege_change)"),
    "T1098": ("auth", "account manipulation (privilege_change)"),
    "T1484": ("auth", "domain policy modification (privilege_change)"),
    "T1047": ("proc", "WMI execution"),
    "T1569": ("proc", "service execution"),
    "T1053": ("proc", "scheduled task"),
    "T1003": ("proc", "credential dumping process"),
    "T1087": ("proc", "account discovery"),
    "T1069": ("proc", "permission group discovery"),
    "T1482": ("proc", "domain trust discovery"),
    "T1033": ("proc", "owner/user discovery"),
    "T1016": ("proc", "network configuration discovery"),
    "T1082": ("proc", "system information discovery"),
    "T1083": ("proc", "file and directory discovery"),
    "T1057": ("proc", "process discovery"),
    "T1560": ("proc", "archive collected data"),
    "T1005": ("proc", "data from local system"),
    "T1018": ("flow", "remote system discovery (DNS / fan-out)"),
    "T1135": ("flow", "network share discovery (SMB fan-out)"),
    "T1046": ("flow", "network service scanning"),
    "T1570": ("flow", "lateral tool transfer (SMB)"),
    "T1039": ("flow", "data from network shared drive"),
    "T1048": ("flow", "exfiltration over alternative protocol"),
    "T1041": ("flow", "exfiltration over C2 channel"),
}


def lanl_kind(tid: str | None):
    if not tid:
        return None
    for k in sorted(LANL_MAP, key=len, reverse=True):
        if tid == k or tid.startswith(k + "."):
            return LANL_MAP[k]
    return None


def props(o):
    p = dict(o.get("properties", []))
    if not p.get("technique_id") and p.get("ttp"):   # emulation-plan flows keep the id only in 'ttp'
        p["technique_id"] = dict(p["ttp"]).get("technique")
    return p


def load_flow(path: Path):
    d = json.loads(path.read_text())
    objs = {o["instance"]: o for o in d["objects"]}
    nodes = {i: o for i, o in objs.items() if "anchors" in o}
    anchor_owner = {a: i for i, o in nodes.items() for a in o["anchors"].values()}
    latch_anchor = {l: a for a, o in objs.items() if o["id"].endswith("_anchor") for l in o.get("latches", [])}
    succ = defaultdict(set)
    for o in objs.values():
        if o["id"] != "dynamic_line":
            continue
        s = anchor_owner.get(latch_anchor.get(o["source"]))
        t = anchor_owner.get(latch_anchor.get(o["target"]))
        if s and t and s != t:
            succ[s].add(t)
    flow = next((props(o) for o in objs.values() if o["id"] == "flow"), {})
    refs = [dict(r[1]).get("url") for r in (flow.get("external_references") or [])]
    return nodes, succ, flow.get("name", path.stem), [r for r in refs if r]


def action_paths(nodes, succ):
    """All maximal action sequences: walk through non-action nodes (conditions, operators, assets)."""
    is_action = {i for i, o in nodes.items() if o["id"] == "action"}

    def next_actions(n, seen=frozenset()):
        out = set()
        for m in succ.get(n, ()):
            if m in seen:
                continue
            out |= {m} if m in is_action else next_actions(m, seen | {m})
        return out

    nxt = {a: next_actions(a) for a in is_action}
    has_pred = {b for a in nxt for b in nxt[a]}
    paths = []

    def dfs(a, path):
        if len(paths) > 5000:
            return
        if not nxt[a] or len(path) > 40:
            paths.append(path)
            return
        for b in nxt[a]:
            if b not in path:
                dfs(b, path + [b])
            else:
                paths.append(path)

    for a in is_action - has_pred or is_action:
        dfs(a, [a])
    return paths


def project(path, nodes):
    steps = []
    for a in path:
        p = props(nodes[a])
        k = lanl_kind(p.get("technique_id"))
        if k and (not steps or steps[-1]["technique"] != p["technique_id"]):
            steps.append({"technique": p["technique_id"], "event_kind": k[0], "lanl_semantics": k[1],
                          "flow_action": (p.get("name") or "").strip(), "action_id": a})
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--min-steps", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for f in sorted(Path(args.corpus).glob("*.afb")):
        nodes, succ, name, refs = load_flow(f)
        best = max((project(p, nodes) for p in action_paths(nodes, succ)), key=len, default=[])
        n_actions = sum(o["id"] == "action" for o in nodes.values())
        summary.append((f.name, n_actions, len(best)))
        if len(best) < args.min_steps:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        tpl = {
            "id": f"AF_{slug}",
            "name": f"{name} (LANL projection)",
            "status": "derived",   # set to 'verified' after a human checks each step against the flow
            "flow_ref": {"corpus": "center-for-threat-informed-defense/attack-flow", "file": f"corpus/{f.name}",
                         "reports": refs},
            "steps": [{**{k: v for k, v in s.items() if k != "action_id"},
                       "source": f"attack-flow:corpus/{f.name}#{s['action_id']}"} for s in best],
        }
        (out / f"{tpl['id']}.yaml").write_text(yaml.safe_dump(tpl, sort_keys=False, allow_unicode=True))
    for row in summary:
        print("\t".join(map(str, row)))


if __name__ == "__main__":
    main()
