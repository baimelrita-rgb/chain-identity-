"""Realism tests for injected links (paper plan section 4.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def discriminator_auc(real: pd.DataFrame, injected: pd.DataFrame, features: list[str], seed: int = 0) -> float:
    """Train a GBDT to separate injected links from real events using *local* features only.

    Target: AUC close to 0.5. Uses 5-fold CV; returns the mean ROC-AUC.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    X = pd.concat([real[features], injected[features]], ignore_index=True)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    y = np.r_[np.zeros(len(real)), np.ones(len(injected))]
    clf = HistGradientBoostingClassifier(random_state=seed)
    return float(cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                 scoring="roc_auc").mean())


def ks_tests(real: pd.DataFrame, injected: pd.DataFrame, cols: list[str]) -> dict[str, dict]:
    return {c: dict(zip(("stat", "p"), map(float, ks_2samp(real[c], injected[c])))) for c in cols}


def point_detector_recall(scores_injected: np.ndarray, threshold: float) -> float:
    """Fraction of injected links a calibrated point detector catches. Should be low."""
    return float((scores_injected >= threshold).mean())


def detectability(real: pd.DataFrame, injected: pd.DataFrame, features: list[str], seed: int = 0,
                  fprs=(1e-2, 1e-3, 1e-4)) -> dict:
    """Supervised single-event upper bound: GBDT with 5-fold out-of-fold scores.

    Unlike the artifact test, this uses signal-carrying features (rarity components), so it measures how well a
    *labelled* point detector could catch individual links. Reported as AUC and recall at fixed false-positive
    rates against a large benign sample, because AUC hides the base-rate problem.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    X = pd.concat([real[features], injected[features]], ignore_index=True)
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    y = np.r_[np.zeros(len(real)), np.ones(len(injected))]
    clf = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced")
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    neg, pos = np.sort(p[y == 0])[::-1], p[y == 1]
    out = {"auc": float(roc_auc_score(y, p)), "n_benign": int(len(neg)), "n_injected": int(len(pos))}
    for f in fprs:
        k = max(1, int(f * len(neg)))
        out[f"recall@fpr={f:g}"] = float((pos > neg[k - 1]).mean())
    return out
