"""Map-free reporting: aggregate the 48x48 grid into 64 named zones (Z-A1 ... Z-H8)."""
import numpy as np, pandas as pd
from .simulate import H, W, SEVERITY_NAMES, severity
from .explain import group_contributions

ZS = 6  # zone size in cells -> 8x8 zones
ROWS = "ABCDEFGH"


def zone_table(model, X, truth=None):
    P = model.predict(X); C, gn = group_contributions(model, X)
    zid = (np.arange(H)[:, None] // ZS) * (W // ZS) + (np.arange(W)[None, :] // ZS); zid = zid.ravel()
    rows = []
    for z in range(64):
        m = np.where(zid == z)[0]; k = m[np.argmax(P["depth"][m])]   # worst cell in the zone
        drv = np.abs(C[m]).mean(0)
        rows.append({"zone": f"Z-{ROWS[z // 8]}{z % 8 + 1}", "forecast_depth_m": P["depth"][k],
                     "interval_lo": P["lo"][k], "interval_hi": P["hi"][k],
                     "p_high_risk": P["p_high"][m].max(), "severity": SEVERITY_NAMES[int(severity(P["depth"][k]))],
                     "alert": bool(P["p_high"][m].max() >= model.thr),
                     "main_driver": gn[int(np.argmax(drv))],
                     **({"actual_depth_m": float(truth[m].max())} if truth is not None else {})})
    return pd.DataFrame(rows).sort_values("p_high_risk", ascending=False).reset_index(drop=True)
