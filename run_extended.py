"""Extended evaluation: multi-horizon, hard-mode benchmark, unseen-extreme-storm test.  python run_extended.py"""
import json, os, joblib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from crisissense.model import CrisisSenseModel, make_dataset
from crisissense.features import FEATURES, GROUPS
from crisissense.train import model_path
from crisissense import evaluate as ev

TRAIN, CAL, TEST, OOD = range(0, 30), range(100, 108), range(200, 210), range(300, 306)
KEYS = ["MAE_m", "highrisk_F1", "highrisk_recall", "highrisk_AUROC", "interval_coverage_80_90", "mean_interval_width_m"]
pick = lambda d: {k: round(d[k], 4) for k in KEYS}
os.makedirs("results", exist_ok=True); os.makedirs("artifacts", exist_ok=True)
out = {"horizon": {}, "hard_mode": {}, "unseen_extreme_storms": {}}

def hard(X, seed=0):
    """Degraded conditions: noisy weather+sensors AND the river sensors offline for half of all samples."""
    X = ev.add_noise(X, 0.5, ("weather", "sensors"), seed); rng = np.random.default_rng(seed)
    X[np.ix_(rng.random(len(X)) < 0.5, [FEATURES.index(f) for f in GROUPS["sensors"]])] = np.nan
    return X

for h in (1, 3, 6):
    Xtr, ytr = make_dataset(TRAIN, 100, rng_seed=1, horizon=h); Xc, yc = make_dataset(CAL, 150, rng_seed=2, horizon=h)
    Xte, yte = make_dataset(TEST, 250, rng_seed=3, horizon=h)
    m = CrisisSenseModel().fit(Xtr, ytr, Xc, yc); m.horizon = h; joblib.dump(m, model_path(h))
    out["horizon"][f"{h}h"] = pick(ev.score(m, Xte, yte)[0]); print("horizon", h, out["horizon"][f"{h}h"])
    if h == 6: full, D = m, (Xtr, ytr, Xc, yc, Xte, yte)
Xtr, ytr, Xc, yc, Xte, yte = D

cfg = {"CrisisSense (5 feeds + modality dropout)": full,
       "5 feeds, no dropout": CrisisSenseModel(dropout=False).fit(Xtr, ytr, Xc, yc),
       "Sensors only": CrisisSenseModel(["sensors"], dropout=False).fit(Xtr, ytr, Xc, yc),
       "Terrain+weather+sensors": CrisisSenseModel(["terrain", "weather", "sensors"], dropout=False).fit(Xtr, ytr, Xc, yc),
       "Terrain+weather (no sensors)": CrisisSenseModel(["terrain", "weather"], dropout=False).fit(Xtr, ytr, Xc, yc)}
Xh = hard(Xte)
for name, m in cfg.items():
    out["hard_mode"][name] = {"easy": pick(ev.score(m, Xte, yte)[0]), "hard": pick(ev.score(m, Xh, yte)[0])}
    print(name, out["hard_mode"][name]["easy"]["highrisk_F1"], out["hard_mode"][name]["hard"]["highrisk_F1"])

Xo, yo = make_dataset(OOD, 250, rng_seed=4, horizon=6, intensity=80)     # training storms peak at <= 55 mm/h
out["unseen_extreme_storms"] = {"in_distribution_test": out["horizon"]["6h"], "extreme_80mm_per_h": pick(ev.score(full, Xo, yo)[0])}
print("OOD", out["unseen_extreme_storms"])
json.dump(out, open("results/metrics_extended.json", "w"), indent=2)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6)); names = list(cfg)
x = np.arange(len(names)); w = .38
ax[0].bar(x - w/2, [out["hard_mode"][n]["easy"]["highrisk_F1"] for n in names], w, label="Normal conditions")
ax[0].bar(x + w/2, [out["hard_mode"][n]["hard"]["highrisk_F1"] for n in names], w, label="Hard mode", color="#c0392b")
ax[0].set_xticks(x); ax[0].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7); ax[0].set_title("High-risk F1: normal vs hard mode"); ax[0].legend()
hs = list(out["horizon"]); ax[1].plot(hs, [out["horizon"][k]["MAE_m"] for k in hs], "o-"); ax[1].set_title("Depth MAE (m) by forecast horizon")
ax[1].plot(hs, [out["horizon"][k]["highrisk_F1"] / 10 for k in hs], "s--", label="F1 / 10"); ax[1].legend()
u = out["unseen_extreme_storms"]; ax[2].bar(["In-distribution", "Unseen extreme (80 mm/h)"], [u["in_distribution_test"]["highrisk_F1"], u["extreme_80mm_per_h"]["highrisk_F1"]])
ax[2].set_ylim(0, 1); ax[2].set_title("High-risk F1: storms stronger than any seen in training")
plt.tight_layout(); plt.savefig("results/extended_evaluation.png", dpi=130); print("done")
