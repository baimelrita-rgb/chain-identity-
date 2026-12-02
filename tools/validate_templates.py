"""Validate chain templates against MITRE ATT&CK (STIX 2.1) and build the template library.

For each template: every technique must exist and be neither revoked nor deprecated; technique names are
added; and ATT&CK Groups whose documented 'uses' relationships cover the template's techniques are listed
(parent-technique level), as secondary evidence that the sequence matches real actor behaviour.

Writes templates/library.yaml with the core library (8-12 templates), reserve and held-out split.

Usage:
    python tools/validate_templates.py <enterprise-attack.json> templates/ [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

LATERAL = ("T1021", "T1550", "T1078", "T1558")


def attack_index(stix_path):
    objs = json.loads(Path(stix_path).read_text())["objects"]
    tech, by_stix = {}, {}
    for o in objs:
        if o["type"] != "attack-pattern":
            continue
        tid = next((r["external_id"] for r in o.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"), None)
        if tid:
            tech[tid] = {"name": o["name"], "revoked": o.get("revoked", False),
                         "deprecated": o.get("x_mitre_deprecated", False)}
            by_stix[o["id"]] = tid
    groups = {o["id"]: (next(r["external_id"] for r in o["external_references"]
                             if r.get("source_name") == "mitre-attack"), o["name"])
              for o in objs if o["type"] == "intrusion-set" and not o.get("revoked")}
    uses = defaultdict(set)
    for o in objs:
        if (o["type"] == "relationship" and o["relationship_type"] == "uses"
                and o["source_ref"] in groups and o["target_ref"] in by_stix and not o.get("revoked")):
            uses[groups[o["source_ref"]]].add(by_stix[o["target_ref"]].split(".")[0])
    version = next((o.get("x_mitre_version") for o in objs if o["type"] == "x-mitre-collection"), None)
    return tech, uses, version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stix")
    ap.add_argument("templates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--core-size", type=int, default=12)
    ap.add_argument("--held-out", type=float, default=0.25)
    args = ap.parse_args()
    tech, uses, version = attack_index(args.stix)
    rows, errors = [], []
    for f in sorted(Path(args.templates).glob("AF_*.yaml")):
        t = yaml.safe_load(f.read_text())
        for s in t["steps"]:
            info = tech.get(s["technique"])
            if info is None or info["revoked"] or info["deprecated"]:
                errors.append(f"{f.name}: {s['technique']} missing/revoked/deprecated")
                continue
            s["technique_name"] = info["name"]
        parents = {s["technique"].split(".")[0] for s in t["steps"]}
        cover = sorted(((len(parents & u) / len(parents), g) for g, u in uses.items()), reverse=True)
        t["group_refs"] = [{"id": g[0], "name": g[1], "coverage": round(c, 2)} for c, g in cover[:3] if c >= 0.5]
        t["attack_version"] = version
        f.write_text(yaml.safe_dump(t, sort_keys=False, allow_unicode=True))
        n_auth = sum(s["event_kind"] == "auth" for s in t["steps"])
        n_lat = sum(s["technique"].startswith(LATERAL) for s in t["steps"])
        rows.append({"id": t["id"], "len": len(t["steps"]), "auth": n_auth, "lateral": n_lat,
                     "kinds": len({s["event_kind"] for s in t["steps"]})})
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)
    # core library: identity-centric (>=1 lateral/credential step), length >= 4, >=2 event kinds;
    # ranked by number of auth steps, then length
    eligible = [r for r in rows if r["lateral"] >= 1 and r["len"] >= 4 and r["kinds"] >= 2]
    eligible.sort(key=lambda r: (-r["auth"], -r["len"], r["id"]))
    core = [r["id"] for r in eligible[: args.core_size]]
    rng = np.random.default_rng(args.seed)
    held = sorted(rng.choice(core, size=max(1, round(len(core) * args.held_out)), replace=False).tolist())
    lib = {"attack_version": version, "selection_seed": args.seed,
           "selection_rule": "lateral/credential step >= 1, length >= 4, event kinds >= 2; rank by #auth, length",
           "core": core, "held_out_test_only": held,
           "reserve": sorted(r["id"] for r in rows if r["id"] not in core)}
    Path(args.templates, "library.yaml").write_text(yaml.safe_dump(lib, sort_keys=False))
    for r in rows:
        tag = "HELD-OUT" if r["id"] in held else "core" if r["id"] in core else "reserve"
        print(f"{r['id']:42s} len={r['len']:2d} auth={r['auth']:2d} lateral={r['lateral']}  {tag}")


if __name__ == "__main__":
    main()
