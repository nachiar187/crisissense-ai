"""Documented synthetic flood-scenario generator (controlled, reproducible).

Each scenario contains the *hidden truth* (flood depth) plus five noisy,
partially-missing observation streams that mimic real feeds:
  terrain (DEM-derived), satellite (cloud-gapped, revisit-limited),
  weather (radar + NWP forecast), sensors (river stage + rain gauges, with
  outages) and public reports (sparse, lagged, with false alarms).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

H = W = 48          # grid cells (1 cell ~ 250 m in the dashboard)
T = 48              # hourly steps per scenario
HORIZON = 6         # forecast lead time (hours)
SENSOR_ROWS = [4, 12, 20, 28, 36, 44]
N_GAUGES = 8
SEVERITY_EDGES = [0.1, 0.3, 0.8]        # metres -> none/minor/moderate/severe
SEVERITY_NAMES = ["None", "Minor", "Moderate", "Severe"]
HIGH_RISK_DEPTH = 0.3                   # "high-risk" = moderate or worse


@dataclass
class Scenario:
    seed: int
    elevation: np.ndarray
    slope: np.ndarray
    hand: np.ndarray            # height above nearest drainage
    dist_river: np.ndarray
    sink: np.ndarray            # local depression index 0..1
    ndvi: np.ndarray
    pop: np.ndarray
    river_mask: np.ndarray
    rain_true: np.ndarray       # (T,H,W) mm/h
    rain_obs: np.ndarray        # radar estimate
    soil_obs: np.ndarray        # antecedent-moisture index from radar
    nwp6: np.ndarray            # (T,H,W) forecast of next-6h rain issued at t
    depth: np.ndarray           # (T,H,W) TRUE flood depth (m)
    stage_true: np.ndarray
    sensor_xy: np.ndarray
    sensor_stage: np.ndarray    # (T,n) NaN = outage
    gauge_xy: np.ndarray
    gauge_rain: np.ndarray      # (T,g) NaN = outage
    sat_water: np.ndarray       # (T,H,W) last cloud-free water index
    sat_age: np.ndarray         # (T,H,W) hours since that observation
    reports: np.ndarray         # (T,H,W) citizen report counts


def severity(depth):
    return np.digitize(depth, SEVERITY_EDGES)


def _smooth_noise(rng, sigma, shape=(H, W)):
    n = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return (n - n.mean()) / (n.std() + 1e-9)


def make_scenario(seed: int, intensity: float | None = None) -> Scenario:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]

    # ---- terrain: sinuous river + valley + micro-relief --------------------
    phase = rng.uniform(0, 2 * np.pi)
    xr = W / 2 + 9 * np.sin(yy[:, 0] / 8 + phase) + rng.uniform(-4, 4)
    river = np.zeros((H, W), bool)
    for y in range(H):
        x = int(np.clip(round(xr[y]), 1, W - 2))
        river[y, x] = river[y, x - 1] = True
    dist, idx = ndi.distance_transform_edt(~river, return_indices=True)
    bed = 0.06 * (H - 1 - yy)                    # river bed falls downstream
    bed_near = bed[idx[0], idx[1]]
    hand = np.clip(0.30 * dist + 0.8 * _smooth_noise(rng, 3.5), 0, None)
    elevation = bed_near + hand
    gy, gx = np.gradient(elevation)
    slope = np.hypot(gy, gx)
    sink = np.clip(ndi.uniform_filter(elevation, 9) - elevation, 0, None)
    sink = np.clip(sink / (np.percentile(sink, 95) + 1e-9), 0, 1)
    ndvi = np.clip(0.5 + 0.25 * _smooth_noise(rng, 5), 0.05, 0.95)
    pop = np.clip(0.5 + 0.6 * _smooth_noise(rng, 4), 0, None)
    pop = pop / pop.max()

    # ---- rainfall: 1-2 moving storm cells ---------------------------------
    rain = 0.3 * rng.random((T, H, W)) * (rng.random((T, 1, 1)) < 0.4)
    n_storm = rng.choice([1, 2], p=[0.7, 0.3])
    for k in range(n_storm):
        peak = intensity if (intensity is not None and k == 0) else rng.uniform(8, 55)
        if k == 1:
            peak *= 0.6
        sig, tp, tw = rng.uniform(7, 13), rng.uniform(10, 30), rng.uniform(5, 10)
        cxp, cyp = rng.uniform(10, W - 10), rng.uniform(10, H - 10)
        ang = rng.uniform(0, 2 * np.pi)
        v = rng.uniform(0.3, 0.9)
        for t in range(T):
            cx = cxp + v * np.cos(ang) * (t - tp)
            cy = cyp + v * np.sin(ang) * (t - tp)
            inten = np.exp(-((t - tp) / tw) ** 2)
            rain[t] += peak * inten * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2))
    rain_obs = np.clip(rain * rng.lognormal(0, 0.15, rain.shape) * 0.95
                       + 0.2 * rng.standard_normal(rain.shape), 0, None)

    # NWP forecast of the next-6h accumulation, with displacement + amplitude error
    nwp6 = np.zeros_like(rain)
    for t in range(T):
        fut = rain[t + 1:t + 1 + HORIZON].sum(0) if t + 1 < T else np.zeros((H, W))
        fut = ndi.shift(ndi.gaussian_filter(fut, 2.5), rng.uniform(-3, 3, 2), order=1, mode="nearest")
        nwp6[t] = np.clip(fut * rng.lognormal(0, 0.3) + 0.5 * rng.standard_normal((H, W)), 0, None)

    # ---- hidden hydrology (ground truth) ----------------------------------
    sat_soil = np.zeros((H, W)); w = np.zeros((H, W)); stage = 0.0
    soil_obs = np.zeros_like(rain); depth = np.zeros_like(rain); stage_true = np.zeros(T)
    so = np.zeros((H, W))
    for t in range(T):
        sat_soil = np.clip(sat_soil * 0.97 + 0.02 * rain[t] * (1 - 0.5 * ndvi), 0, 1)
        so = np.clip(so * 0.97 + 0.02 * rain_obs[t] * (1 - 0.5 * ndvi), 0, 1)
        soil_obs[t] = so
        inc = 0.0015 * rain[t] * (0.3 + 0.7 * sat_soil) * (1 - 0.4 * ndvi) * (0.5 + 2.5 * sink)
        w = 0.85 * w + inc
        stage = 0.92 * stage + 0.015 * rain[max(t - 1, 0)].mean()
        stage_true[t] = stage
        fluvial = np.clip(stage - hand, 0, None) * np.exp(-dist / 15)
        depth[t] = ndi.gaussian_filter(w + fluvial, 0.7)

    # ---- observation streams ------------------------------------------------
    s_y = np.array(SENSOR_ROWS); s_x = np.clip(np.round(xr[s_y]), 0, W - 1).astype(int)
    sensor_xy = np.stack([s_x, s_y], 1)
    sensor_stage = stage_true[:, None] * (0.95 + 0.02 * np.arange(len(s_y))) \
        + 0.05 * rng.standard_normal((T, len(s_y)))
    for j in range(len(s_y)):
        if rng.random() < 0.4:
            a = rng.integers(0, T - 12); sensor_stage[a:a + rng.integers(6, 13), j] = np.nan
    gauge_xy = np.stack([rng.integers(0, W, N_GAUGES), rng.integers(0, H, N_GAUGES)], 1)
    gauge_rain = rain[:, gauge_xy[:, 1], gauge_xy[:, 0]] + 0.5 * rng.standard_normal((T, N_GAUGES))
    for j in range(N_GAUGES):
        if rng.random() < 0.3:
            a = rng.integers(0, T - 10); gauge_rain[a:a + rng.integers(5, 11), j] = np.nan
    gauge_rain = np.clip(gauge_rain, 0, None)

    sat_water = np.zeros_like(rain); sat_age = np.zeros_like(rain)
    last = np.zeros((H, W)); age = np.full((H, W), float(T))
    off = rng.integers(0, 8)
    for t in range(T):
        age += 1
        if (t - off) % 8 == 0 and t >= off:
            f = np.clip(0.1 + 0.04 * rain[t].mean(), 0, 0.7)
            cloud = _smooth_noise(rng, 4) > np.quantile(rng.standard_normal(10000), 1 - f)
            obs = np.clip((depth[t] > 0.1) * 0.9 + 0.1 * rng.standard_normal((H, W)), 0, 1)
            clear = ~cloud
            last[clear] = obs[clear]; age[clear] = 0
        sat_water[t] = np.maximum(last, river); sat_age[t] = age

    lam = 0.6 * pop * np.clip(depth, 0, 1.5) * (depth > 0.15) + 0.01
    reports = np.zeros_like(depth)
    reports[1:] = rng.poisson(lam[:-1])           # 1-hour reporting lag

    return Scenario(seed, elevation, slope, hand, dist, sink, ndvi, pop, river, rain, rain_obs,
                    soil_obs, nwp6, depth, stage_true, sensor_xy, sensor_stage, gauge_xy,
                    gauge_rain, sat_water, sat_age, reports)
