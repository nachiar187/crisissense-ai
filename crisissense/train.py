"""Train + save a model for a forecast horizon (used by the dashboard and train_model.py)."""
import os, joblib
from .model import CrisisSenseModel, make_dataset

def model_path(h=6): return "artifacts/model.joblib" if h == 6 else f"artifacts/model_h{h}.joblib"

def train_and_save(horizon=6, path=None):
    path = path or model_path(horizon)
    Xtr, ytr = make_dataset(range(0, 30), 100, rng_seed=1, horizon=horizon)   # same seeds as run_pipeline.py
    Xc, yc = make_dataset(range(100, 108), 150, rng_seed=2, horizon=horizon)
    model = CrisisSenseModel().fit(Xtr, ytr, Xc, yc); model.horizon = horizon
    os.makedirs(os.path.dirname(path), exist_ok=True); joblib.dump(model, path)
    return model
