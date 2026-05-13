#!/usr/bin/env python3
"""Compatibility entrypoint for autograders that expect test.py at repo root."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cgm_meal_detection.model import load_model
from cgm_meal_detection.pipeline import predict_test_file


def main() -> None:
    model = load_model("model.pkl")
    predictions = predict_test_file(model, "test.csv")
    pd.DataFrame(predictions).to_csv("Result.csv", index=False, header=False)


if __name__ == "__main__":
    main()
