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
