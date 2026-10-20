"""CrisisSense AI dashboard .  Run:  streamlit run app.py"""
import os, joblib, numpy as np, plotly.graph_objects as go, streamlit as st
from crisissense.simulate import make_scenario, H, W, T, HORIZON, SEVERITY_NAMES, severity, HIGH_RISK_DEPTH
from crisissense.features import build_features, GROUPS
from crisissense.explain import explain_cell
import json
from crisissense.train import model_path, train_and_save
from crisissense.zones import zone_table
from crisissense.geo import PRESETS, risk_map

st.set_page_config(page_title="CrisisSense AI", layout="wide")
st.title("CrisisSense AI - multimodal flood impact forecasting")
st.caption("Research / educational prototype on documented synthetic scenarios - not a production warning system.")


@st.cache_resource
def load_model(h):
    try:
        return joblib.load(model_path(h))
    except Exception:       # missing file, or saved with a different scikit-learn version
        with st.spinner(f"Training the {h}-hour model for this environment (one-time, about 1 minute)..."):
            return train_and_save(h)


@st.cache_data
def scenario(seed): return make_scenario(seed)


with st.sidebar:
    st.header("Scenario")
    h = st.radio("Forecast horizon (hours ahead)", [1, 3, 6], index=2, horizontal=True)
    seed = st.selectbox("Storm scenario (held-out)", list(range(200, 210)))
    sc = scenario(seed); peak_t = int(np.argmax(sc.depth.max((1, 2))))
    t = st.slider("Current hour (t)", 6, T - HORIZON - 1, max(6, peak_t - 8))
    st.header("Live inputs (toggle feeds)")
    drop = [g for g in GROUPS if not st.checkbox(g.capitalize(), True,
            help="Untick to simulate this feed going offline; the forecast updates instantly.")]
    scale = st.slider("What-if: rain forecast x", 0.0, 2.0, 1.0, 0.1)
    show_truth = st.checkbox(f"Reveal ground truth at t+{h}h", False)
    st.header("Map location")
    place = st.selectbox("Place the analysis area at", list(PRESETS), 0)
    lat0, lon0 = PRESETS[place] or (st.number_input("Latitude", value=10.0, format="%.4f"), st.number_input("Longitude", value=77.0, format="%.4f"))
    metric = st.radio("Colour map by", ["p_high_risk", "forecast_depth_m", "unc"],
                      format_func=lambda m: {"p_high_risk": "P(high-risk)", "forecast_depth_m": "Forecast depth", "unc": "Uncertainty"}[m])

model = load_model(h)
X = build_features(sc, t, fcst_scale=scale, drop=drop)
P = model.predict(X)
Z = zone_table(model, X, sc.depth[t + h].ravel() if show_truth else None)
width = P["hi"] - P["lo"]

c = st.columns(4)
c[0].metric("Forecast valid for", f"hour {t + h}")
c[1].metric("Zones on alert", f"{int(Z.alert.sum())} / 64")
c[2].metric("Max forecast depth", f"{P['depth'].max():.2f} m")
c[3].metric("Mean uncertainty (90% interval)", f"{width.mean():.2f} m", help="Widens automatically when feeds are missing.")
if drop: st.warning(f"Feeds offline: {', '.join(drop)} - note how uncertainty grows.")

st.subheader("Risk map - where will disruption become severe?")
st.plotly_chart(risk_map(Z, sc, lat0, lon0, metric, show_truth), width="stretch")
st.caption("The 12 km x 12 km synthetic scenario is georeferenced to the chosen place for demonstration; hover a zone for forecast, interval and drivers. Basemap tiles need an internet connection.")

st.subheader("Highest-risk zones")
top = Z.head(15).iloc[::-1]
fig = go.Figure(go.Bar(y=top.zone, x=top.forecast_depth_m, orientation="h",
                       error_x=dict(type="data", symmetric=False, array=top.interval_hi - top.forecast_depth_m,
                                    arrayminus=top.forecast_depth_m - top.interval_lo),
                       marker_color=["#c0392b" if a else "#9ab" for a in top.alert], name="forecast"))
if show_truth:
    fig.add_trace(go.Scatter(y=top.zone, x=top.actual_depth_m, mode="markers", marker=dict(symbol="x", size=10, color="black"), name="actual"))
fig.update_layout(height=430, xaxis_title="Forecast flood depth at t+h (m), bars = 90% interval, red = alert",
                  margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")
cols = ["zone", "severity", "forecast_depth_m", "interval_lo", "interval_hi", "p_high_risk", "alert", "main_driver"]
st.dataframe(Z[cols + (["actual_depth_m"] if show_truth else [])].head(20).style.format(
    {c_: "{:.2f}" for c_ in ["forecast_depth_m", "interval_lo", "interval_hi", "p_high_risk", "actual_depth_m"]}), width="stretch")

st.subheader("Why this zone? - evidence and uncertainty")
zsel = st.selectbox("Zone", list(Z.zone), 0)
r_, c_ = "ABCDEFGH".index(zsel[2]), int(zsel[3]) - 1
cells = [(r_ * 6 + i) * W + c_ * 6 + j for i in range(6) for j in range(6)]
k = cells[int(np.argmax(P["depth"][cells]))]; ex = explain_cell(model, X[k])
a, b = st.columns(2)
a.markdown(f"**Worst cell in {zsel}** - forecast {P['depth'][k]:.2f} m ({SEVERITY_NAMES[int(severity(P['depth'][k]))]})  \n"
           f"**90% interval:** {P['lo'][k]:.2f} - {P['hi'][k]:.2f} m  \n**P(high-risk):** {P['p_high'][k]:.0%}")
g = ex["groups"]
b.plotly_chart(go.Figure(go.Bar(x=list(g.values()), y=[n.capitalize() for n in g], orientation="h",
               marker_color=["#c0392b" if v > 0 else "#2980b9" for v in g.values()])).update_layout(
    title="Contribution by modality (m, + raises forecast)", height=260, margin=dict(l=10, r=10, t=40, b=10)), width="stretch")
st.write("Top contributing signals: " + ", ".join(f"`{f}` ({v:+.2f} m)" for f, v in ex["top"]))

st.subheader("Updating as new observations arrive")
y, x = divmod(k, W); ts = list(range(6, T - h))
preds = [model.predict(build_features(sc, tt, fcst_scale=scale, drop=drop))["p_high"][k] for tt in ts]
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=[tt + h for tt in ts], y=preds, name="P(high-risk) issued " + str(h) + "h earlierh earlier"))
fig2.add_trace(go.Scatter(x=list(range(T)), y=(sc.depth[:, y, x] >= HIGH_RISK_DEPTH).astype(float), name="Actually high-risk", line=dict(dash="dot")))
fig2.add_vline(x=t + h, line_color="gray")
fig2.update_layout(height=300, xaxis_title="Hour", yaxis_title="Probability", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig2, width="stretch")

with st.expander("Evaluation summary (held-out synthetic storms)"):
    try:
        E = json.load(open("results/metrics_extended.json")); M = json.load(open("results/metrics.json"))
        import pandas as pd
        st.markdown("**Multi-horizon forecast quality**")
        st.dataframe(pd.DataFrame(E["horizon"]).T[["MAE_m", "highrisk_F1", "highrisk_recall", "interval_coverage_80_90"]])
        st.markdown("**Hard mode** (noisy inputs and sensors offline half the time): high-risk F1")
        st.dataframe(pd.DataFrame({k: {"normal": v["easy"]["highrisk_F1"], "hard mode": v["hard"]["highrisk_F1"]} for k, v in E["hard_mode"].items()}).T)
        st.markdown("**Unseen extreme storms (80 mm/h, training max 55)**")
        st.dataframe(pd.DataFrame(E["unseen_extreme_storms"]).T[["MAE_m", "highrisk_F1", "highrisk_recall", "interval_coverage_80_90"]])
        st.caption("All results are on synthetic data (proof of method), not real-world accuracy.")
    except Exception:
        st.info("Run `python run_pipeline.py` and `python run_extended.py` to generate the evaluation summary.")
