#!/usr/bin/env python3
"""Generate Result.csv predictions from test.csv."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cgm_meal_detection.config import MODEL_FILE, RESULT_FILE
from cgm_meal_detection.model import load_model
from cgm_meal_detection.pipeline import predict_test_file


def main() -> None:
    model = load_model(MODEL_FILE)
    predictions = predict_test_file(model, "data/raw/test.csv")

    Path(RESULT_FILE).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(RESULT_FILE, index=False, header=False)
    print(f"Predictions saved to {RESULT_FILE}")


if __name__ == "__main__":
    main()
