"""Per-event evidence: calibrated log-likelihood ratio lam(x) = log p1(x) / p0(x) from point-detector components.

One gradient-boosted classifier per event kind separates injected chain links (training split, full chains
and decoys) from a uniform sample of benign events of the same days. Every rarity component gets a
monotone-increasing constraint: a rarer event never counts as less suspicious. This keeps lam from
learning quirks of the chain generator in places where rarity says the opposite, and makes the model
transferable to held-out templates.

Because the classes are re-sampled, the classifier's logit is log p1/p0 + log(n_pos / n_neg); subtracting
the sampling log-odds gives the likelihood ratio itself (the prior P(attack) is NOT folded in - the path
statistic's threshold plays that role). ``normalize`` then enforces E_0[e^lam] = 1 empirically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = {
    "auth": ["s_uh", "s_sd", "s_ctx", "s_time", "s_fan", "remote", "cred_switch"],
    "proc": ["s_hp", "s_up", "s_uh", "s_time"],
}


class EvidenceModel:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.models, self.offset, self.norm = {}, {}, {}

    def _X(self, kind: str, df: pd.DataFrame) -> np.ndarray:
        return df[FEATURES[kind]].astype(float).to_numpy()

    def fit(self, kind: str, pos: pd.DataFrame, neg: pd.DataFrame) -> "EvidenceModel":
        X = np.vstack([self._X(kind, pos), self._X(kind, neg)])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        mono = [1 if f.startswith("s_") else 0 for f in FEATURES[kind]]
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           monotonic_cst=mono, early_stopping=True, validation_fraction=0.1,
                                           random_state=self.seed)
        m.fit(X, y)
        self.models[kind] = m
        self.offset[kind] = float(np.log(len(pos) / len(neg)))
        return self

    def normalize(self, kind: str, benign: pd.DataFrame) -> float:
        """Shift lam so that E_0[e^lam] = 1 on a held-out benign sample (supermartingale condition of the
        path statistic). Returns log E_0[e^lam] before the shift (0 for a perfectly calibrated model)."""
        self.norm[kind] = 0.0
        lam = self.llr(kind, benign)
        z = float(np.log(np.mean(np.exp(np.minimum(lam, 50.0)))))
        self.norm[kind] = z
        return z

    def llr(self, kind: str, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        return (self.models[kind].decision_function(self._X(kind, df)) - self.offset[kind]
                - self.norm.get(kind, 0.0))
