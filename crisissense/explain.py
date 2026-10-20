"""Occlusion-based evidence: how much does each modality / feature change the forecast?"""
from __future__ import annotations
import numpy as np
from .features import FEATURES, GROUPS, GROUP_OF


def group_contributions(model, X):
    """(n_cells, n_groups) change in predicted depth when a modality is removed.
    Positive = that modality pushes the forecast UP."""
    base = model.predict(X)["depth"]; out = []
    for g in GROUPS:
        Xm = X.copy(); Xm[:, [FEATURES.index(f) for f in GROUPS[g]]] = np.nan
        out.append(base - model.predict(Xm)["depth"])
    return np.stack(out, 1), list(GROUPS)


def explain_cell(model, x):
    """Group- and feature-level evidence for one cell (x: 1D feature vector)."""
    rows = [x.copy()]
    for f in FEATURES:
        r = x.copy(); r[FEATURES.index(f)] = np.nan; rows.append(r)
    pred = model.predict(np.array(rows))["depth"]
    feat = {f: float(pred[0] - pred[i + 1]) for i, f in enumerate(FEATURES)}
    grp = {g: float(sum(feat[f] for f in fs)) for g, fs in GROUPS.items()}
    top = sorted(feat.items(), key=lambda kv: -abs(kv[1]))[:5]
    return {"groups": grp, "features": feat, "top": top}
