#!/usr/bin/env python3
"""Compatibility entrypoint for autograders that expect train.py at repo root."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cgm_meal_detection.model import save_model
from cgm_meal_detection.pipeline import train_classifier


def main() -> None:
    file_pairs = [
        ("CGMData.csv", "InsulinData.csv"),
        ("CGM_patient2.csv", "Insulin_patient2.csv"),
    ]
    model = train_classifier(file_pairs)
    save_model(model, "model.pkl")


if __name__ == "__main__":
    main()
