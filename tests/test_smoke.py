import numpy as np
from crisissense.simulate import make_scenario, H, W
from crisissense.features import build_features, FEATURES
from crisissense.model import CrisisSenseModel, make_dataset
from crisissense.explain import explain_cell

def test_end_to_end():
    sc = make_scenario(1); X = build_features(sc, 20)
    assert X.shape == (H * W, len(FEATURES))
    # no leakage: features at t must not change if the future is altered
    sc2 = make_scenario(1); sc2.reports[21:] += 99; sc2.sat_water[21:] = 0
    assert np.allclose(np.nan_to_num(build_features(sc2, 20)), np.nan_to_num(X))
    Xt, yt = make_dataset(range(3), 40); Xc, yc = make_dataset(range(50, 52), 40)
    m = CrisisSenseModel().fit(Xt, yt, Xc, yc); P = m.predict(Xc)
    assert (P["lo"] <= P["depth"] + 1e-9).all() and (P["depth"] <= P["hi"] + 1e-9).all()
    Xm = Xc.copy(); Xm[:, :] = np.nan
    assert np.isfinite(m.predict(Xm)["depth"]).all()          # all feeds missing still works
    assert set(explain_cell(m, Xc[0])["groups"]) == {"terrain", "satellite", "weather", "sensors", "reports"}
