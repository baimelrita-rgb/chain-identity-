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


class PValueEvidence:
    """Label-free evidence: an e-value calibrator applied to the point detector's benign p-value.

    p = (1 + #{benign reference scores >= s}) / (n + 1) is (conservatively) uniform under benign behaviour, and
    for kappa in (0, 1) the calibrator e = kappa * p^(kappa - 1) satisfies E_0[e] <= 1 (Vovk & Wang, 2021).
    So lam = log(kappa) + (kappa - 1) * log(p) is a valid log e-value: it needs no attack labels and keeps
    the Ville bound behind the path-GLR threshold. Uses only the detector's ``score`` column.
    """

    def __init__(self, kappa: float = 0.5):
        self.kappa, self.ref = kappa, {}

    def fit_benign(self, kind: str, scores) -> "PValueEvidence":
        self.ref[kind] = np.sort(np.asarray(scores, dtype=np.float64))
        return self

    def llr(self, kind: str, df: pd.DataFrame) -> np.ndarray:
        ref = self.ref[kind]
        s = df["score"].to_numpy(dtype=np.float64)
        ge = len(ref) - np.searchsorted(ref, s, side="left")
        p = (1.0 + ge) / (len(ref) + 1.0)
        return np.log(self.kappa) + (self.kappa - 1.0) * np.log(p)


class ComponentPValueEvidence(PValueEvidence):
    """Label-free evidence from every rarity component separately: lam = log mean_k kappa * p_k^(kappa - 1).

    Each component's benign p-value is calibrated to an e-value and the e-values are averaged; an average of
    e-values is an e-value, so E_0[e^lam] <= 1 still holds, and an event that is extreme in a single component is
    not washed out by the sum score.
    """

    COMPONENTS = {"auth": ["s_uh", "s_sd", "s_ctx", "s_time", "s_fan"], "proc": ["s_hp", "s_up", "s_uh", "s_time"]}

    def fit_benign(self, kind: str, df: pd.DataFrame) -> "ComponentPValueEvidence":
        self.ref[kind] = {c: np.sort(df[c].to_numpy(dtype=np.float64)) for c in self.COMPONENTS[kind]}
        return self

    def llr(self, kind: str, df: pd.DataFrame) -> np.ndarray:
        es = []
        for c, ref in self.ref[kind].items():
            s = df[c].to_numpy(dtype=np.float64)
            p = (1.0 + len(ref) - np.searchsorted(ref, s, side="left")) / (len(ref) + 1.0)
            es.append(self.kappa * p ** (self.kappa - 1.0))
        return np.log(np.mean(es, axis=0))


class RareEdgeRuleEvidence:
    """Rule-based path baseline in the spirit of Latte (Liu et al., 2018) and Hopper (Ho et al., 2021).

    No likelihood ratio and no calibration: an event scores +1 if it uses a rare edge (user->host logon or
    host->process start above the benign q-quantile of its rarity) or switches credentials, and -1 otherwise.
    Accumulated along linked paths without self-normalization or extension cost, the path statistic counts
    the rare steps of a login path net of ordinary ones, which is how these systems rank suspicious paths.
    """

    RARE = {"auth": "s_uh", "proc": "s_hp"}

    def __init__(self, q: float = 0.99):
        self.q, self.thr = q, {}

    def fit_benign(self, kind: str, df: pd.DataFrame) -> "RareEdgeRuleEvidence":
        self.thr[kind] = float(np.quantile(df[self.RARE[kind]].to_numpy(dtype=np.float64), self.q))
        return self

    def llr(self, kind: str, df: pd.DataFrame) -> np.ndarray:
        rare = df[self.RARE[kind]].to_numpy(dtype=np.float64) >= self.thr[kind]
        if kind == "auth" and "cred_switch" in df:
            rare = rare | (df["cred_switch"].fillna(0).to_numpy(dtype=np.float64) > 0)
        return np.where(rare, 1.0, -1.0)
