# Chain templates

Every template is a **projection of a documented CTID Attack Flow** onto the techniques LANL can observe.
Nothing is invented: the order is the order of the flow, and each step's `source` points to the exact action
(`attack-flow:corpus/<file>.afb#<action instance id>`).

## How they are produced (reproducible)
```bash
git clone --depth 1 https://github.com/center-for-threat-informed-defense/attack-flow ext/attack-flow
curl -L -o ext/enterprise-attack.json https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json
python tools/afb_extract.py ext/attack-flow/corpus templates          # longest action path per flow -> LANL projection
python tools/validate_templates.py ext/enterprise-attack.json templates  # ATT&CK check, names, group refs, library.yaml
```
1. **Extraction** (`afb_extract.py`): rebuilds the action graph of each `.afb` flow (through conditions/operators),
   takes the longest action path, and keeps only steps whose technique maps to a LANL event (`LANL_MAP`).
2. **Validation** (`validate_templates.py`): every technique must exist in ATT&CK (currently v20.1) and be neither
   revoked nor deprecated. It adds `technique_name`, plus `group_refs`: ATT&CK Groups whose documented `uses` cover
   ≥50% of the template's parent techniques (secondary evidence).
3. **Library** (`library.yaml`): core = at least one lateral/credential step, ≥4 steps, ≥2 event kinds. Ranked by
   number of auth steps. 25% of the core set (seeded) is **held out**: those templates appear only in test (E7).

## Status
- `derived` — produced automatically and sourced. The injector accepts it.
- `verified` — derived, plus a person read each step against the flow and its report. Required before submission.
- `draft` — hand-written. The injector refuses it unless `allow_drafts=True`.

## Event mapping and roles
`event_kind` ∈ {auth, proc, flow}. The injector re-attributes each replayed real event by technique:
`T1021`/`T1570` move to a new host; `T1550` moves and switches identity; `T1558`/`T1136`/`T1098`/`T1484`
switch identity (`privilege_change`). Chain length (3–8) is a contiguous window of the template.
