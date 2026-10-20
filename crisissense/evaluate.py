"""Metrics: forecast error, spatial overlap, calibration, update lead-time, robustness."""
from __future__ import annotations
import numpy as np
from .simulate import HIGH_RISK_DEPTH, HORIZON, T, severity, make_scenario
from .features import build_features, GROUPS, FEATURES
from .model import _f1


def auroc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def macro_f1(ytrue, ypred, k=4):
    f = []
    for c in range(k):
        t, p = ytrue == c, ypred == c
        tp = (t & p).sum(); den = 2 * tp + (~t & p).sum() + (t & ~p).sum()
        f.append(2 * tp / den if den else np.nan)
    return float(np.nanmean(f))


def ece(y, p, bins=10):
    e = 0.0; b = np.minimum((p * bins).astype(int), bins - 1)
    for i in range(bins):
        m = b == i
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return [(float(p[b == i].mean()), float(y[b == i].mean())) for i in range(bins) if (b == i).sum() > 20]


def score(model, X, y):
    P = model.predict(X); yb = y >= HIGH_RISK_DEPTH; pb = P["p_high"] >= model.thr
    tp = (yb & pb).sum()
    return {
        "MAE_m": float(np.abs(P["depth"] - y).mean()),
        "RMSE_m": float(np.sqrt(((P["depth"] - y) ** 2).mean())),
        "severity_macroF1": macro_f1(severity(y), severity(P["depth"])),
        "highrisk_F1": float(_f1(yb, pb)),
        "highrisk_precision": float(tp / max(1, pb.sum())),
        "highrisk_recall": float(tp / max(1, yb.sum())),
        "highrisk_IoU": float(tp / max(1, (yb | pb).sum())),
        "highrisk_AUROC": auroc(yb, P["p_high"]),
        "ECE": ece(yb, P["p_high"]),
        "interval_coverage_80_90": float(((y >= P["lo"]) & (y <= P["hi"])).mean()),
        "mean_interval_width_m": float((P["hi"] - P["lo"]).mean()),
    }, P


def drop_groups(X, groups):
    X = X.copy()
    for g in groups: X[:, [FEATURES.index(f) for f in GROUPS[g]]] = np.nan
    return X


def add_noise(X, level, groups=("weather", "sensors"), seed=0):
    rng = np.random.default_rng(seed); X = X.copy()
    for g in groups:
        for f in GROUPS[g]:
            j = FEATURES.index(f); sd = np.nanstd(X[:, j]) + 1e-9
            X[:, j] += level * sd * rng.standard_normal(len(X))
    return X


def lead_time(model, seeds, thr=None):
    """Hours between first alert (forecast issued at t) and actual onset of high-risk depth."""
    thr = model.thr if thr is None else thr; leads = []; hit = tot = 0
    for s in seeds:
        sc = make_scenario(s); mask = sc.depth >= HIGH_RISK_DEPTH
        onset = np.where(mask.any(0), mask.argmax(0), -1).ravel()
        alert = np.full(onset.shape, -1)
        for t in range(6, T - HORIZON):
            p = model.predict(build_features(sc, t))["p_high"] >= thr
            new = p & (alert < 0); alert[new] = t
        fl = onset >= 0; tot += fl.sum(); ok = fl & (alert >= 0) & (alert <= onset)
        hit += ok.sum(); leads += list((onset - alert)[ok])
    return {"median_lead_h": float(np.median(leads)) if leads else 0.0,
            "mean_lead_h": float(np.mean(leads)) if leads else 0.0,
            "early_warning_rate": float(hit / max(1, tot))}


def physics_baseline(X):
    """Naive rule: depth = max(0, river stage - HAND). Used as a reference."""
    st = X[:, FEATURES.index("stage")]; h = X[:, FEATURES.index("hand")]
    return np.nan_to_num(np.clip(st - h, 0, None))
