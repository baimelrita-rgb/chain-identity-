# Chain templates

Each template is a sequence of ATT&CK techniques **taken from a documented source**: a CTID Attack Flow,
an ATT&CK Evaluations emulation plan, or an ATT&CK Group `uses` relationship. Invented sequences are not allowed.

Rules:
- Every step has a `source` reference. A template with `source: TODO` is a **draft** and the injector refuses to use it unless `--allow-drafts` is passed.
- `event_kind` must be representable in LANL: `auth`, `proc`, or `flow`.
- `constraints` describe how the replayed real event is re-attributed (same user as prev link, new host, etc.).
