"""Reproduce every number and figure:  python run_pipeline.py"""
import json, os, time, joblib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from crisissense.simulate import *
from crisissense.features import GROUPS, build_features
from crisissense.model import CrisisSenseModel, make_dataset
from crisissense import evaluate as ev
from crisissense.explain import group_contributions

OUT = "results"; os.makedirs(OUT, exist_ok=True); os.makedirs("artifacts", exist_ok=True)
TRAIN, CAL, TEST = range(0, 30), range(100, 108), range(200, 210)   # disjoint storm scenarios
t0 = time.time()
Xtr, ytr = make_dataset(TRAIN, 100, rng_seed=1); Xc, yc = make_dataset(CAL, 150, rng_seed=2)
Xte, yte = make_dataset(TEST, 250, rng_seed=3)
print("data", Xtr.shape, Xc.shape, Xte.shape, f"{time.time()-t0:.0f}s")

full = CrisisSenseModel().fit(Xtr, ytr, Xc, yc); joblib.dump(full, "artifacts/model.joblib")
res = {}
res["full_model"], P = ev.score(full, Xte, yte)
yb = yte >= HIGH_RISK_DEPTH
res["baseline_physics_rule"] = {"MAE_m": float(np.abs(ev.physics_baseline(Xte) - yte).mean()),
                                "highrisk_F1": float(ev._f1(yb, ev.physics_baseline(Xte) >= HIGH_RISK_DEPTH))}
res["baseline_mean_predictor"] = {"MAE_m": float(np.abs(ytr.mean() - yte).mean())}
print("full", res["full_model"], f"{time.time()-t0:.0f}s")

# ---- ablation: single-modality vs multimodal ----
abl = {}
for name, gs in {"terrain only": ["terrain"], "weather only": ["weather"], "sensors only": ["sensors"],
                 "satellite only": ["satellite"], "reports only": ["reports"],
                 "terrain+weather": ["terrain", "weather"],
                 "terrain+weather+sensors": ["terrain", "weather", "sensors"]}.items():
    m = CrisisSenseModel(gs, dropout=False).fit(Xtr, ytr, Xc, yc); abl[name] = ev.score(m, Xte, yte)[0]
    print(name, round(abl[name]["MAE_m"], 3), round(abl[name]["highrisk_F1"], 3))
abl["ALL 5 modalities (CrisisSense)"] = res["full_model"]; res["ablation"] = abl

# ---- robustness: missing modality + noise ----
rob = {"none": res["full_model"]}
for g in GROUPS:
    rob[f"missing {g}"] = ev.score(full, ev.drop_groups(Xte, [g]), yte)[0]
rob["missing sensors+satellite"] = ev.score(full, ev.drop_groups(Xte, ["sensors", "satellite"]), yte)[0]
noise = {}
for lv in [0, 0.25, 0.5, 1.0]:
    noise[str(lv)] = ev.score(full, ev.add_noise(Xte, lv), yte)[0]
res["robustness_missing"] = rob; res["robustness_noise"] = noise
nodrop = CrisisSenseModel(dropout=False).fit(Xtr, ytr, Xc, yc)
res["dropout_benefit_missing_sensors+satellite"] = {
    "with_modality_dropout": rob["missing sensors+satellite"]["MAE_m"],
    "without": ev.score(nodrop, ev.drop_groups(Xte, ["sensors", "satellite"]), yte)[0]["MAE_m"]}

# ---- update responsiveness ----
res["early_warning"] = ev.lead_time(full, list(TEST)[:5])
print("lead", res["early_warning"], f"{time.time()-t0:.0f}s")
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=2)

from crisissense.figures import make_all
make_all(full, res, OUT)
print('done', f'{time.time()-t0:.0f}s')
