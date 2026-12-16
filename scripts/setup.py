#!/usr/bin/env python3
"""Idempotent setup: generate data → pipeline → train model.
Skips each step if outputs already exist."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()


def main() -> None:
    db_path = Path(os.environ.get("DATABASE_PATH", "data/keepme.db"))
    model_path = Path(os.environ.get("ARTIFACTS_PATH", "artifacts")) / "best_model.pkl"
    raw_customers = Path(os.environ.get("RAW_DATA_PATH", "data/raw")) / "customers.csv"

    if not raw_customers.exists():
        print("[setup] Generating mock data...")
        from scripts.generate_mock_data import main as gen
        gen()
    else:
        print("[setup] Mock data exists — skipping generation.")

    if not db_path.exists():
        print("[setup] Running data pipeline...")
        from src.pipeline.run import run_pipeline
        run_pipeline()
    else:
        print("[setup] Database exists — skipping pipeline.")

    if not model_path.exists():
        print("[setup] Training ML models...")
        from src.ml.train import train
        train()
    else:
        print("[setup] Model artifact exists — skipping training.")

    print("[setup] Complete!")


if __name__ == "__main__":
    main()
