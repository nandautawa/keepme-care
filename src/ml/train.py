"""Train churn prediction models with MLflow tracking. Saves best model as artifact."""
import json
import os
import pickle
import sqlite3
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

load_dotenv()

CATEGORICAL_COLS = [
    "gender", "partner", "dependents", "phone_service", "multiple_lines",
    "internet_service", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies", "contract",
    "paperless_billing", "payment_method",
]
NUMERIC_COLS = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def _load_data(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(
        "SELECT c.*, cl.churn_flag "
        "FROM customers c "
        "JOIN churn_labels cl ON c.customer_id = cl.customer_id",
        conn,
    )
    conn.close()

    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("Unknown").astype(str)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["churn_flag"] = df["churn_flag"].astype(int)
    return df


def _make_pipeline(clf) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("cat", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_COLS),
        ("num", StandardScaler(), NUMERIC_COLS),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def _evaluate(pipeline, X_test, y_test) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
    }


def train(db_path: str = None, artifacts_path: str = None) -> None:
    db_path = db_path or os.environ.get("DATABASE_PATH", "data/keepme.db")
    apath = Path(artifacts_path or os.environ.get("ARTIFACTS_PATH", "artifacts"))
    apath.mkdir(parents=True, exist_ok=True)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("keepme-churn-prediction")

    print(f"[train] Loading data from {db_path}...")
    df = _load_data(db_path)
    X = df[FEATURE_COLS]
    y = df["churn_flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[train] Train: {len(X_train):,}  Test: {len(X_test):,}  "
          f"Churn rate: {y.mean():.1%}")

    candidates = [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=500, C=1.0, random_state=42, class_weight="balanced"),
            {"C": 1.0, "max_iter": 500, "class_weight": "balanced"},
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=100, max_depth=12, random_state=42,
                class_weight="balanced", n_jobs=-1
            ),
            {"n_estimators": 100, "max_depth": 12},
        ),
        (
            "GradientBoosting",
            GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=4,
                subsample=0.8, random_state=42
            ),
            {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4},
        ),
    ]

    best_roc = -1.0
    best_pipeline = None
    best_name = ""
    best_metrics: dict = {}

    for name, clf, params in candidates:
        with mlflow.start_run(run_name=name):
            pipeline = _make_pipeline(clf)
            pipeline.fit(X_train, y_train)
            metrics = _evaluate(pipeline, X_test, y_test)

            mlflow.log_params({**params, "model_type": name})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipeline, name="model",
                skops_trusted_types=["sklearn.tree._classes.BaseDecisionTree",
                                     "sklearn.tree._tree.Tree"],
            )

            print(f"  {name}: ROC-AUC={metrics['roc_auc']:.4f}  "
                  f"F1={metrics['f1']:.4f}  "
                  f"Precision={metrics['precision']:.4f}  "
                  f"Recall={metrics['recall']:.4f}")

            if metrics["roc_auc"] > best_roc:
                best_roc = metrics["roc_auc"]
                best_pipeline = pipeline
                best_name = name
                best_metrics = metrics

    # Register best model
    with mlflow.start_run(run_name=f"BEST_{best_name}"):
        mlflow.log_params({"best_model": best_name})
        mlflow.log_metrics(best_metrics)
        mlflow.sklearn.log_model(
            best_pipeline,
            name="model",
            registered_model_name="KeepMe-ChurnPredictor",
            input_example=X_test.head(1),
            skops_trusted_types=["sklearn.tree._classes.BaseDecisionTree",
                                  "sklearn.tree._tree.Tree"],
        )

    # Save local artifacts
    with open(apath / "best_model.pkl", "wb") as f:
        pickle.dump(best_pipeline, f)

    with open(apath / "feature_names.json", "w") as f:
        json.dump(FEATURE_COLS, f)

    metadata = {
        "model_name": best_name,
        "threshold": 0.5,
        **best_metrics,
    }
    with open(apath / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[train] Best model: {best_name} (ROC-AUC={best_roc:.4f})")
    print(f"[train] Artifacts saved to {apath}")


if __name__ == "__main__":
    train()
