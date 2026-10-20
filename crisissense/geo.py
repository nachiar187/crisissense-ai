"""Georeferencing: place the 48x48 analysis grid (250 m cells) on a real-world map."""
import numpy as np, plotly.graph_objects as go
from .simulate import H, W
from .zones import ZS, ROWS

CELL_KM = 0.25
PRESETS = {"Kochi, Kerala": (9.9312, 76.2673), "Chennai, Tamil Nadu": (13.0827, 80.2707),
           "Guwahati, Assam": (26.1445, 91.7362), "Mumbai, Maharashtra": (19.0760, 72.8777),
           "Patna, Bihar": (25.5941, 85.1376), "Custom": None}
COLORS = {"p_high_risk": ("P(high-risk)", "YlOrRd", 1.0), "forecast_depth_m": ("Forecast depth (m)", "Blues", 1.5),
          "unc": ("Uncertainty width (m)", "Purples", 0.8)}


def _ll(lat0, lon0, r, c):
    """Cell-corner (row r, col c) -> (lon, lat). Grid centred on (lat0, lon0), row 0 = north."""
    dlat = CELL_KM / 111.32; dlon = CELL_KM / (111.32 * np.cos(np.radians(lat0)))
    return lon0 + (c - W / 2) * dlon, lat0 + (H / 2 - r) * dlat


def zone_geojson(lat0, lon0):
    feats = []
    for zr in range(8):
        for zc in range(8):
            r0, r1, c0, c1 = zr * ZS, (zr + 1) * ZS, zc * ZS, (zc + 1) * ZS
            ring = [_ll(lat0, lon0, r, c) for r, c in [(r0, c0), (r0, c1), (r1, c1), (r1, c0), (r0, c0)]]
            feats.append({"type": "Feature", "id": f"Z-{ROWS[zr]}{zc + 1}", "properties": {},
                          "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}})
    return {"type": "FeatureCollection", "features": feats}


def risk_map(Z, sc, lat0, lon0, metric="p_high_risk", show_truth=False, height=560):
    Z = Z.copy(); Z["unc"] = Z.interval_hi - Z.interval_lo
    title, cs, zmax = COLORS[metric]
    hover = (Z.zone + "<br>Severity: " + Z.severity + "<br>Forecast: " + Z.forecast_depth_m.round(2).astype(str) + " m (90%: "
             + Z.interval_lo.round(2).astype(str) + "-" + Z.interval_hi.round(2).astype(str) + ")<br>P(high-risk): "
             + (Z.p_high_risk * 100).round(0).astype(int).astype(str) + "%<br>Main driver: " + Z.main_driver)
    if show_truth and "actual_depth_m" in Z: hover += "<br>Actual: " + Z.actual_depth_m.round(2).astype(str) + " m"
    fig = go.Figure(go.Choroplethmap(geojson=zone_geojson(lat0, lon0), locations=Z.zone, z=Z[metric], zmin=0, zmax=zmax,
                                     colorscale=cs, marker_opacity=0.6, marker_line_width=0.6, marker_line_color="#555",
                                     text=hover, hoverinfo="text", colorbar=dict(title=title)))
    ys, xs = np.where(sc.river_mask)
    ll = np.array([_ll(lat0, lon0, y + .5, x + .5) for y, x in zip(ys, xs)])
    fig.add_trace(go.Scattermap(lon=ll[:, 0], lat=ll[:, 1], mode="markers", marker=dict(size=4, color="#1f77b4"), name="River", hoverinfo="skip"))
    sl = np.array([_ll(lat0, lon0, y + .5, x + .5) for x, y in sc.sensor_xy])
    fig.add_trace(go.Scattermap(lon=sl[:, 0], lat=sl[:, 1], mode="markers", marker=dict(size=10, color="black"), name="River-stage sensors"))
    al = Z[Z.alert]
    if len(al):
        cent = {f["id"]: np.mean(f["geometry"]["coordinates"][0][:4], 0) for f in zone_geojson(lat0, lon0)["features"]}
        fig.add_trace(go.Scattermap(lon=[cent[z][0] for z in al.zone], lat=[cent[z][1] for z in al.zone], mode="text",
                                    text=al.zone, textfont=dict(size=10, color="#7b0000"), name="Alert zones", hoverinfo="skip"))
    fig.update_layout(map=dict(style="open-street-map", center=dict(lat=lat0, lon=lon0), zoom=11.2),
                      height=height, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02))
    return fig
