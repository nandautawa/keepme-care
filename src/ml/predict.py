"""Load the trained model and run inference for a single customer."""
import json
import os
import pickle
from pathlib import Path

import pandas as pd

_cache: dict = {}


def _load() -> None:
    if _cache:
        return
    apath = Path(os.environ.get("ARTIFACTS_PATH", "artifacts"))
    model_path = apath / "best_model.pkl"
    if not model_path.exists():
        raise RuntimeError(
            f"Model artifact not found at {model_path}. "
            "Run: python src/ml/train.py"
        )
    with open(model_path, "rb") as f:
        _cache["model"] = pickle.load(f)
    with open(apath / "feature_names.json") as f:
        _cache["features"] = json.load(f)
    with open(apath / "model_metadata.json") as f:
        _cache["metadata"] = json.load(f)


def predict_single(customer_row: pd.Series) -> dict:
    """
    Given a pandas Series containing the feature columns, return a dict with:
      - churn_probability: float [0, 1]
      - churn_risk: 'high' | 'medium' | 'low'
      - threshold: float
    """
    _load()
    features = _cache["features"]
    model = _cache["model"]
    threshold = _cache["metadata"].get("threshold", 0.5)

    df = customer_row[features].to_frame().T
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("Unknown")
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(0)

    prob = float(model.predict_proba(df)[0, 1])
    risk = "high" if prob >= 0.65 else ("medium" if prob >= 0.35 else "low")
    return {"churn_probability": round(prob, 4), "churn_risk": risk, "threshold": threshold}
