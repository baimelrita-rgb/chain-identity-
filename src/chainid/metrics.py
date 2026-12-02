"""Chain-level metrics, including the Detection Progress Ratio (DPR)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ChainResult:
    chain_id: str
    link_times: list[float]          # sorted timestamps of the k links
    alert_time: float | None         # first alert attributed to this chain (None = missed)


def detection_progress_ratio(r: ChainResult, miss_value: float = np.inf) -> float:
    """DPR = j*/k, where j* = number of links that occurred up to (and including) the first alert.

    Alerts before the first link count as j* = 0 (they are not attributable to the chain and are
    clipped to the first link by convention: DPR = 1/k). Missed chains return ``miss_value``.
    """
    if r.alert_time is None:
        return miss_value
    k = len(r.link_times)
    j = int(np.searchsorted(np.asarray(r.link_times), r.alert_time, side="right"))
    if j == 0:
        j = 1
    return j / k


def summarize(results: list[ChainResult], progress_grid=(0.25, 0.5, 0.75, 1.0)) -> dict:
    dprs = np.array([detection_progress_ratio(r) for r in results])
    detected = np.isfinite(dprs)
    out = {
        "n_chains": len(results),
        "chain_recall": float(detected.mean()) if len(results) else 0.0,
        "mean_dpr_detected": float(dprs[detected].mean()) if detected.any() else float("nan"),
    }
    for p in progress_grid:
        out[f"recall@{int(p * 100)}%"] = float((dprs <= p + 1e-9).mean()) if len(results) else 0.0
    return out
