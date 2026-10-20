"""Leakage-safe feature builder: only information available at hour t is used."""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi
from .simulate import H, W, Scenario

GROUPS = {
    "terrain":   ["elev", "slope", "hand", "dist_river", "sink"],
    "satellite": ["ndvi", "sat_water", "sat_age", "sat_water_nbr"],
    "weather":   ["rain1", "rain3", "rain6", "rain24", "soil_sat", "nwp_fcst6"],
    "sensors":   ["stage", "stage_trend", "stage_minus_hand", "gauge_rain"],
    "reports":   ["rep3", "rep_nbr"],
}
FEATURES = [f for g in GROUPS.values() for f in g]
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}
_GRID = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 2).astype(float)


def _idw(vals, xy):
    ok = ~np.isnan(vals)
    if not ok.any():
        return np.full(H * W, np.nan)
    d2 = ((_GRID[:, None, :] - xy[ok][None]) ** 2).sum(-1)
    wgt = 1.0 / (d2 + 1.0)
    return (wgt * vals[ok]).sum(1) / wgt.sum(1)


def build_features(sc: Scenario, t: int, fcst_scale: float = 1.0, drop=()) -> np.ndarray:
    """Return (H*W, n_features) at time t. `drop` = modality groups to blank out (NaN)."""
    ws = lambda a, k: a[max(0, t - k + 1):t + 1].sum(0)
    rep3 = ndi.gaussian_filter(ws(sc.reports, 3), 1.5)
    s = sc.sensor_stage
    stage_i = _idw(s[t], sc.sensor_xy)
    prev = s[max(t - 3, 0)]
    trend_i = _idw(s[t] - prev, sc.sensor_xy)
    cols = {
        "elev": sc.elevation, "slope": sc.slope, "hand": sc.hand,
        "dist_river": sc.dist_river, "sink": sc.sink,
        "ndvi": sc.ndvi, "sat_water": sc.sat_water[t], "sat_age": sc.sat_age[t],
        "sat_water_nbr": ndi.uniform_filter(sc.sat_water[t], 5),
        "rain1": sc.rain_obs[t], "rain3": ws(sc.rain_obs, 3), "rain6": ws(sc.rain_obs, 6),
        "rain24": ws(sc.rain_obs, 24), "soil_sat": sc.soil_obs[t],
        "nwp_fcst6": sc.nwp6[t] * fcst_scale,
        "stage": stage_i.reshape(H, W), "stage_trend": trend_i.reshape(H, W),
        "stage_minus_hand": stage_i.reshape(H, W) - sc.hand,
        "gauge_rain": _idw(sc.gauge_rain[t], sc.gauge_xy).reshape(H, W),
        "rep3": rep3, "rep_nbr": ndi.uniform_filter(rep3, 5),
    }
    X = np.stack([np.asarray(cols[f], np.float32).ravel() for f in FEATURES], 1)
    for g in drop:
        X[:, [FEATURES.index(f) for f in GROUPS[g]]] = np.nan
    return X
