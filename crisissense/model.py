"""Multimodal forecaster: gradient boosting + conformalised quantile intervals.

* Mean model       -> expected flood depth at t+6h
* Quantile models  -> 10%/90% bounds, widened by split-conformal calibration (CQR)
* Classifier       -> P(high-risk: depth >= 0.3 m), with F1-tuned alert threshold
* Modality dropout -> training augmentation so missing feeds degrade gracefully
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGR, HistGradientBoostingClassifier as HGC
from .features import FEATURES, GROUPS
from .simulate import HIGH_RISK_DEPTH, make_scenario, HORIZON, T
from .features import build_features


def make_dataset(seeds, cells_per_step=120, t_range=None, rng_seed=0, horizon=HORIZON, intensity=None):
    rng = np.random.default_rng(rng_seed)
    t_range = t_range or (6, T - horizon)
    Xs, ys = [], []
    for s in seeds:
        sc = make_scenario(s, intensity)
        for t in range(*t_range):
            idx = rng.choice(sc.depth[0].size, cells_per_step, replace=False)
            Xs.append(build_features(sc, t)[idx]); ys.append(sc.depth[t + horizon].ravel()[idx])
    return np.vstack(Xs), np.concatenate(ys)


def modality_dropout(X, p=0.3, copies=2, seed=0):
    rng = np.random.default_rng(seed); out = [X]
    for _ in range(copies):
        Xa = X.copy()
        for g, fs in GROUPS.items():
            rows = rng.random(len(X)) < p
            Xa[np.ix_(rows, [FEATURES.index(f) for f in fs])] = np.nan
        out.append(Xa)
    return np.vstack(out)


class CrisisSenseModel:
    def __init__(self, groups=None, alpha=0.1, dropout=True, seed=0):
        self.groups = list(groups or GROUPS)
        self.cols = [FEATURES.index(f) for g in self.groups for f in GROUPS[g]]
        self.alpha, self.dropout, self.seed = alpha, dropout, seed
        kw = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, random_state=seed)
        self.mean = HGR(**kw)
        self.lo = HGR(loss="quantile", quantile=alpha / 2, **kw)
        self.hi = HGR(loss="quantile", quantile=1 - alpha / 2, **kw)
        self.clf = HGC(**kw)
        self.q = 0.0; self.thr = 0.5; self.horizon = HORIZON

    def _sub(self, X): return X[:, self.cols]

    def fit(self, X, y, Xc, yc):
        Xt, yt = (modality_dropout(X, seed=self.seed), np.tile(y, 3)) if self.dropout else (X, y)
        Xt = self._sub(Xt)
        self.mean.fit(Xt, yt); self.lo.fit(Xt, yt); self.hi.fit(Xt, yt)
        self.clf.fit(Xt, yt >= HIGH_RISK_DEPTH)
        # split-conformal calibration of the interval (CQR) on held-out scenarios
        lo, hi = self.lo.predict(self._sub(Xc)), self.hi.predict(self._sub(Xc))
        score = np.maximum(lo - yc, yc - hi); n = len(yc)
        self.q = float(np.quantile(score, min(1, np.ceil((n + 1) * (1 - self.alpha)) / n)))
        # alert threshold maximising F1 on calibration data
        p = self.clf.predict_proba(self._sub(Xc))[:, 1]; yb = yc >= HIGH_RISK_DEPTH
        best = max(np.linspace(0.1, 0.9, 33), key=lambda th: _f1(yb, p >= th))
        self.thr = float(best)
        return self

    def predict(self, X):
        Xs = self._sub(X)
        d = np.clip(self.mean.predict(Xs), 0, None)
        lo = np.clip(self.lo.predict(Xs) - self.q, 0, None)
        hi = np.maximum(self.hi.predict(Xs) + self.q, d)
        lo = np.minimum(lo, d)
        return {"depth": d, "lo": lo, "hi": hi, "p_high": self.clf.predict_proba(Xs)[:, 1]}


def _f1(y, p):
    tp = (y & p).sum(); return 2 * tp / max(1, 2 * tp + (~y & p).sum() + (y & ~p).sum())
