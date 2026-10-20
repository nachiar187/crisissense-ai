"""Map-free result figures (regenerated from the saved model + metrics.json)."""
import json, joblib, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .simulate import *
from .features import GROUPS, build_features
from .model import make_dataset
from . import evaluate as ev
from .explain import group_contributions
from .zones import zone_table
from .geo import risk_map, PRESETS

def make_all(model, res, out="results", test=range(200, 210)):
    Xte, yte = make_dataset(test, 250, rng_seed=3); P = model.predict(Xte); yb = yte >= HIGH_RISK_DEPTH
    # 1 ablation
    abl = res["ablation"]; names = list(abl); col = ["#9ab"] * (len(names) - 1) + ["#c0392b"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].barh(names, [abl[n]["highrisk_F1"] for n in names], color=col); ax[0].set_title("High-risk F1 (higher better)")
    ax[1].barh(names, [abl[n]["MAE_m"] for n in names], color=col); ax[1].set_title("Depth MAE, m (lower better)")
    plt.tight_layout(); plt.savefig(f"{out}/ablation.png", dpi=130); plt.close()
    # 2 robustness + calibration
    rob, noise = res["robustness_missing"], res["robustness_noise"]; ks = list(rob)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].bar(range(len(ks)), [rob[k]["highrisk_F1"] for k in ks]); ax[0].set_xticks(range(len(ks)))
    ax[0].set_xticklabels(ks, rotation=40, ha="right"); ax[0].set_title("Robustness to missing feeds (F1)")
    lv = list(noise); ax[1].plot([float(l) for l in lv], [noise[l]["MAE_m"] for l in lv], "o-")
    ax[1].set_title("MAE vs input noise"); ax[1].set_xlabel("noise (x std)")
    r = ev.reliability(yb, P["p_high"]); ax[2].plot([0, 1], [0, 1], "k--"); ax[2].plot(*zip(*r), "o-")
    ax[2].set_title(f"Reliability (ECE={res['full_model']['ECE']:.3f})"); ax[2].set_xlabel("predicted P(high-risk)"); ax[2].set_ylabel("observed")
    plt.tight_layout(); plt.savefig(f"{out}/robustness_calibration.png", dpi=130); plt.close()
    # 3 predicted vs actual + severity confusion matrix
    rng = np.random.default_rng(0); i = rng.choice(len(yte), 6000, replace=False)
    cm = np.zeros((4, 4), int)
    for a, b in zip(severity(yte), severity(P["depth"])): cm[a, b] += 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].scatter(yte[i], P["depth"][i], s=4, alpha=.4); ax[0].plot([0, 2.5], [0, 2.5], "r--")
    ax[0].set_xlabel("actual depth (m)"); ax[0].set_ylabel("forecast depth (m)"); ax[0].set_title("Forecast vs actual")
    ax[1].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for a in range(4):
        for b in range(4): ax[1].text(b, a, f"{cm[a, b]}", ha="center", va="center", fontsize=8)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(SEVERITY_NAMES); ax[1].set_yticks(range(4)); ax[1].set_yticklabels(SEVERITY_NAMES)
    ax[1].set_xlabel("forecast severity"); ax[1].set_ylabel("actual severity"); ax[1].set_title("Severity confusion matrix (row-normalised colour)")
    plt.tight_layout(); plt.savefig(f"{out}/forecast_vs_actual.png", dpi=130); plt.close()
    # 4 zone ranking with uncertainty, one test storm near peak
    sc = make_scenario(list(test)[2]); t = max(8, int(np.argmax(sc.depth.max((1, 2)))) - HORIZON)
    Z = zone_table(model, build_features(sc, t), sc.depth[t + HORIZON].ravel()).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5)); y = np.arange(len(Z))
    ax.barh(y, Z.forecast_depth_m, xerr=[Z.forecast_depth_m - Z.interval_lo, Z.interval_hi - Z.forecast_depth_m],
            color=["#c0392b" if a else "#9ab" for a in Z.alert], capsize=3)
    ax.scatter(Z.actual_depth_m, y, marker="x", color="k", zorder=5, label="actual depth (revealed)")
    ax.set_yticks(y); ax.set_yticklabels(Z.zone); ax.set_xlabel("flood depth at t+6h (m)")
    ax.set_title(f"Top-15 at-risk zones, forecast with 90% interval (red = alert), hour {t}"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{out}/zone_ranking.png", dpi=130); plt.close()
    # 5 evidence by modality across high-risk cells
    X = build_features(sc, t); C, gn = group_contributions(model, X); m = model.predict(X)["p_high"] >= model.thr
    fig, ax = plt.subplots(figsize=(6, 4)); ax.barh(gn, np.abs(C[m]).mean(0) if m.any() else np.zeros(5), color="#2c7fb8")
    ax.set_title("Mean evidence per modality in alert zones (m)"); plt.tight_layout()
    plt.savefig(f"{out}/evidence_by_modality.png", dpi=130); plt.close()
    zt = zone_table(model, X, sc.depth[t + HORIZON].ravel())
    lat0, lon0 = PRESETS["Kochi, Kerala"]
    risk_map(zt, sc, lat0, lon0, "p_high_risk", True).write_html(f"{out}/risk_map.html", include_plotlyjs="cdn")
