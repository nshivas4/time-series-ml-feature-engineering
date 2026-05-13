#!/usr/bin/env python3
"""Train the CGM meal/no-meal classifier."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cgm_meal_detection.config import MODEL_FILE
from cgm_meal_detection.model import save_model
from cgm_meal_detection.pipeline import train_classifier


def main() -> None:
    file_pairs = [
        ("data/raw/CGMData.csv", "data/raw/InsulinData.csv"),
        ("data/raw/CGM_patient2.csv", "data/raw/Insulin_patient2.csv"),
    ]

    model = train_classifier(file_pairs)

    Path(MODEL_FILE).parent.mkdir(parents=True, exist_ok=True)
    save_model(model, MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
