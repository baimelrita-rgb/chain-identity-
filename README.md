# chain-identity

Detecting long, quiet, multi-stage attack chains at the **identity** level, where every single link is below the alert threshold of point detectors.

| Document | Contents |
|---|---|
| [`docs/PAPER_PLAN.md`](docs/PAPER_PLAN.md) | Research question, hypotheses, contributions, formal definitions (incl. DPR), paper structure, experiment matrix E1–E7, baselines, timeline, risks |
| [`docs/DATASETS.md`](docs/DATASETS.md) | Required datasets: LANL 2015, CERT r6.2, ATT&CK/CTID sources, optional OpTC, and the injected-chain benchmark we release |
| [`configs/injection_grid.yaml`](configs/injection_grid.yaml) | Controlled injection parameters (gap × signal grid + sensitivity axes) |
| [`templates/`](templates) | ATT&CK chain templates (drafts until every step is sourced) |

## Code (`src/chainid`)
- `lanl.py` — streaming parsers for LANL files and conversion to per-day parquet
- `graph.py` — heterogeneous temporal graph snapshots (PyG `HeteroData`, 1-hour windows, inductive vocab)
- `injector.py` — replay-based chain injector (real donor events, per-user timing, percentile-controlled signal)
- `realism.py` — discriminator test (GBDT AUC → 0.5), KS-tests, point-detector recall
- `metrics.py` — Detection Progress Ratio and chain-level recall

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # add ,graph for torch_geometric
.venv/bin/pytest -q
```
Raw data goes under `data/` (git-ignored; see `docs/DATASETS.md` for download sources and licences).
