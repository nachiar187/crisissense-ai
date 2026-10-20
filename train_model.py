"""Quick (re)train, about 1 minute per horizon:  python train_model.py   (or: python train_model.py all)"""
import sys
from crisissense.train import train_and_save
for h in ([1, 3, 6] if "all" in sys.argv else [6]):
    train_and_save(h); print(f"Saved model for {h}h horizon")
