# CrisisSense AI - Multimodal Disaster Impact Forecasting

**Team NeuraNova** | AI Innovation Hackathon 2026 (Women in AI) | Track 1: AI/ML Methodology | Challenge 01

| | |
|---|---|
| **Team name** | NeuraNova |
| **Team leader** | PARUVATHANACHIAR P |
| **Team members** | PARUVATHANACHIAR P, YOGADHARSHINI S, YOGA VARSHINI S |
| **Selected problem statement** | Challenge 01: CrisisSense AI - Multimodal Disaster Impact Forecasting (Advanced) |
| **Stage 1 reference code** | WAI-SCR-798987 |

## Problem description
During floods and severe storms, decision-makers receive fragmented, noisy and incomplete information from weather feeds, satellite imagery, sensors and public reports. Most tools detect disruption only after it happens and rely on a single source. The challenge is to estimate **where disruption will become severe before ground conditions fully reveal it**, to expose the evidence behind each prediction, and to keep working when inputs are missing, noisy or changing.

## Proposed solution
CrisisSense AI fuses **five modalities** into one continuously updated forecast of flood depth, severity (None / Minor / Moderate / Severe) and probability of high risk **6 hours ahead**, shown on an interactive risk map with ranked zones. Every forecast comes with a calibrated **90% uncertainty interval** and an **evidence breakdown** (which modality and which signal drove it).

## Key features
- Multimodal fusion: terrain (DEM), satellite water index and vegetation, weather (radar rainfall + NWP forecast), river-stage and rain-gauge sensors, public reports.
- Spatial forecast: depth, severity and P(high-risk) for a 48x48 grid, summarised in 64 named zones (Z-A1 ... Z-H8) on an interactive map.
- Evidence layer: occlusion-based attribution per modality and per feature.
- Uncertainty: conformalised quantile intervals that widen automatically when feeds are missing.
- Multi-horizon forecasts (1 h, 3 h, 6 h) selectable in the dashboard.
- Live updates and what-if analysis: toggle feeds offline, scale the rain forecast, replay time.
- Robustness: modality-dropout training; tested with missing feeds and injected noise.
- Evaluation suite: ablation (single vs multimodal), calibration, early-warning lead time, baselines.

## Technology stack
Python 3.10+, NumPy, SciPy, scikit-learn (HistGradientBoosting), pandas, Plotly, Streamlit, Matplotlib, joblib, pytest.

## Methodology
1. **Scenario simulator** (`crisissense/simulate.py`): sinuous river valley, 1-2 moving storm cells, hidden hydrology (soil saturation, pluvial ponding, fluvial overflow) as ground truth. Observation streams carry realistic defects: radar bias and noise, forecast displacement error, cloud-gapped 8-hour satellite revisits, sensor outages, lagged public reports with false alarms.
2. **Leakage-safe features** (`features.py`): 21 features in 5 modality groups using only data available at forecast time (verified by a unit test). Includes physics-informed signals such as river stage minus height above nearest drainage (HAND).
3. **Models** (`model.py`): gradient-boosted trees for expected depth at t+6h, 10%/90% quantile models, and a high-risk (depth >= 0.3 m) classifier with an F1-tuned alert threshold.
4. **Uncertainty**: split-conformal correction of the quantile interval (CQR) on separate calibration storms.
5. **Missing-data robustness**: random modality dropout during training; NaN-native trees.
6. **Explainability** (`explain.py`): remove a modality/feature and measure the change in forecast.
7. **Evaluation** (`evaluate.py`, `run_pipeline.py`): disjoint train / calibration / test storm seeds (0-29 / 100-107 / 200-209).

## Architecture / workflow
```
 Terrain  Satellite  Weather  Sensors  Reports
    \        |          |        |        /
     +-------+----------+--------+-------+
                        |
            Leakage-safe feature builder (21 features, 5 groups)
                        |
      +-----------------+------------------+
      |                 |                  |
 Depth model     10/90% quantile      High-risk classifier
      |            models + CQR             |
      +-----------------+------------------+
                        |
     Forecast: depth, severity, P(high-risk), 90% interval
                        |
        Evidence (occlusion)  ->  Dashboard: risk map, zone ranking,
                                  evidence, feed toggles, what-if
```

## Installation
```bash
git clone https://github.com/nachiar187/crisissense-ai
cd crisissense-ai
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Usage
```bash
streamlit run app.py        # interactive dashboard (retrains the model automatically if needed)
python train_model.py       # optional: retrain the model only (~1 min)
python run_pipeline.py      # full training + evaluation, writes results/ (~3 min)
python run_extended.py      # multi-horizon, hard-mode and unseen-storm evaluation (~4 min)
python train_model.py all   # optional: retrain the 1h/3h/6h models
pytest -q tests             # smoke test incl. no-future-data-leakage check
```
Dashboard: choose a held-out storm and the current hour, switch feeds on/off, change the rain-forecast scale, place the area on the map (preset city or custom latitude/longitude), and select a zone to see its evidence. Basemap tiles need an internet connection.

## Dataset information
- **Documented synthetic scenarios** generated by `simulate.py` (seeded, reproducible), as permitted by the challenge ("documented synthetic sensor streams; controlled synthetic scenarios").
- 48x48 cells (250 m), 48 hourly steps per storm, 6-hour forecast horizon. 30 training, 8 calibration and 10 test storms.
- The map placement of the synthetic area at a real city is for demonstration only; it is not real terrain of that place.
- No personal or sensitive data is used.

## Models used
| Model | Purpose |
|---|---|
| HistGradientBoostingRegressor | Expected flood depth at t+6h |
| HistGradientBoostingRegressor (quantile 0.05 / 0.95) + conformal calibration | 90% prediction interval |
| HistGradientBoostingClassifier | P(high-risk), alert threshold tuned for F1 |

## Results (held-out storms 200-209, synthetic data; `results/metrics.json`)
| Metric | CrisisSense AI | Physics-rule baseline | Mean predictor |
|---|---|---|---|
| Depth MAE | **0.016 m** | 0.049 m | 0.125 m |
| High-risk F1 | **0.926** | 0.709 | n/a |
| Precision / Recall / IoU | 0.914 / 0.939 / 0.863 | | |
| Severity macro-F1 (4 classes) | 0.841 | | |
| AUROC / ECE | 0.998 / 0.004 | | |
| 90% interval coverage | 0.928 | | |
| Early warning | 99.5% of flooded cells alerted before onset, median lead 6 h | | |

**Ablation (high-risk F1 / MAE):** terrain only 0.64 / 0.071; weather only 0.29 / 0.093; satellite only 0.54 / 0.078; reports only 0.47 / 0.091; sensors only 0.89 / 0.028; terrain+weather 0.82 / 0.030; terrain+weather+sensors 0.928 / 0.014; **all five 0.926 / 0.016**. No single feed suffices. Sensors carry most signal, and the full model is the only one trained to survive outages.

**Robustness:** sensors missing F1 0.839 (interval width 0.07 m to 0.15 m); weather missing 0.896; sensors+satellite missing 0.826 with coverage still about 0.94. Without modality dropout the same outage gives MAE 0.051 m versus 0.030 m with it. Heavy input noise degrades accuracy (F1 0.78 / 0.64 / 0.45 at 0.25 / 0.5 / 1.0 x std); we report this openly.

## Extended evaluation (added on 20 Oct; `python run_extended.py`, `results/metrics_extended.json`)
**Multi-horizon forecasting** (separate model per lead time):

| Horizon | Depth MAE (m) | High-risk F1 | Recall | 90% interval coverage |
|---|---|---|---|---|
| 1 h | 0.008 | 0.953 | 0.961 | 0.921 |
| 3 h | 0.010 | 0.941 | 0.959 | 0.931 |
| 6 h | 0.016 | 0.926 | 0.939 | 0.928 |

Error grows and intervals widen with lead time, as expected.

**Hard-mode benchmark.** Normal conditions are close to saturated, so we also test with noisy weather and sensor inputs (0.5 x std) *and* river sensors offline for half of all samples:

| Model | F1 normal | F1 hard mode | MAE hard mode (m) |
|---|---|---|---|
| CrisisSense (5 feeds + modality dropout) | 0.926 | 0.702 | 0.051 |
| 5 feeds, no dropout | 0.927 | 0.495 | 0.057 |
| Sensors only | 0.886 | 0.357 | 0.084 |
| Terrain+weather+sensors | 0.928 | 0.498 | 0.057 |
| Terrain+weather (no sensors) | 0.823 | 0.735 | 0.043 |

Reading: the modality-dropout model is far more robust than every model that depends on sensors (hard-mode F1 0.70 vs 0.49 without dropout and 0.36 sensors-only). **Honest note:** the terrain+weather model that ignores sensors entirely scores slightly higher in this specific stress test (0.73), because it is never misled by corrupted sensors, but it is clearly worse in normal conditions (0.82 vs 0.93). Closing that gap (e.g. learning to down-weight corrupted sensors) is future work.

**Unseen extreme storms** (peak 80 mm/h; training storms peaked at <= 55 mm/h):

| | MAE (m) | High-risk F1 | Recall | 90% interval coverage |
|---|---|---|---|---|
| In-distribution test | 0.016 | 0.926 | 0.939 | 0.928 |
| Unseen extreme storms | 0.048 | 0.902 | 0.839 | 0.792 |

Performance degrades under distribution shift: recall drops and the interval coverage (0.79) falls below the 0.90 target although intervals widen. This is a known limitation of tree models and of conformal calibration under shift.

![Extended evaluation](results/extended_evaluation.png)

## Screenshots / demo
Result figures (generated by the pipeline):

![Ablation](results/ablation.png)
![Robustness and calibration](results/robustness_calibration.png)
![Forecast vs actual](results/forecast_vs_actual.png)
![Zone ranking](results/zone_ranking.png)
![Evidence by modality](results/evidence_by_modality.png)

Interactive map (standalone, open in a browser): `results/risk_map.html`.

<!-- Dashboard screenshots: add the images to docs/screenshots/ and uncomment
![Risk map](docs/screenshots/risk_map.png)
![Evidence panel](docs/screenshots/evidence.png)
-->

**Live Demo:** 
**You can view the live application here: [CrisisSense AI Live Demo] (https://crisissense-ai-jnui.onrender.com/)** 

## Limitations
- **Results come from synthetic data** in which sensors are highly informative, so scores are optimistic. They show the method works and is robust, not real-world accuracy.
- Simplified hydrology: no urban drainage, dams, tides or 2-D hydraulic routing.
- Satellite and report streams are simulated; real data brings new noise and biases.
- Occlusion attribution approximates contribution; it is not SHAP.
- Research and educational prototype. Not an operational warning or evacuation system.

## Future scope
- Validate on a real flood event: Copernicus/SRTM DEM, Sentinel-1/2 flood masks, GPM IMERG or IMD rainfall, public gauge data.
- Add temporal and graph-based models, scenario simulation and uncertainty recalibration under distribution shift.
- Extend to landslides and storm surge.

## Responsible AI
Lawful, documented synthetic data only; no personal data; uncertainty always communicated; clearly a research prototype; limitations documented above.

## Development timeline and AI-assisted development disclosure
- **Before the hackathon (Stage 1, idea screening):** the concept and a synthetic-data prototype (simulator, model, evaluation, dashboard) , an AI assistant, directed by the team.
- **During the hackathon window (20 Oct 2026):** added multi-horizon forecasting (1/3/6 h models), the hard-mode benchmark, the unseen-extreme-storm test, the dashboard horizon selector and evaluation panel (developed with Claude AI assistance, directed by the team). [TEAM TO ADD: other work done today, e.g. GitHub setup, deployment, screenshots, demo video]

## External resources / attributions
Python, NumPy, SciPy, pandas, scikit-learn, Plotly, Streamlit, Matplotlib, joblib, pytest (open-source libraries, see `requirements.txt`). Basemap tiles: OpenStreetMap contributors. Methods: conformalised quantile regression (Romano et al., 2019); gradient boosting (scikit-learn). Problem statement: AI Innovation Hackathon 2026, Women in AI Research, Innovation & Entrepreneurship Club.

## Project structure
```
app.py              Streamlit dashboard         run_pipeline.py   full train + evaluate
train_model.py      quick retrain               run_extended.py   extra evaluation
                    tests/            smoke + leakage test
crisissense/        simulate, features, model, explain, evaluate, zones, geo, figures, train
results/            metrics.json, figures, risk_map.html
```
