"""End-to-end training and prediction pipeline."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import RANDOM_STATE
from .extraction import extract_data
from .feature_engineering import extract_features
from .model import build_model


def build_dataset(file_pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Build training features and labels from multiple subject file pairs."""
    meal_features = []
    no_meal_features = []

    for cgm_path, insulin_path in file_pairs:
        if not os.path.exists(cgm_path) or not os.path.exists(insulin_path):
            continue

        meal_windows, no_meal_windows = extract_data(cgm_path, insulin_path)

        for window in meal_windows:
            features = extract_features(window)
            if features is not None:
                meal_features.append(features)

        for window in no_meal_windows:
            features = extract_features(window)
            if features is not None:
                no_meal_features.append(features)

    if not meal_features or not no_meal_features:
        raise ValueError("No training data was extracted. Check data paths and file names.")

    X = np.vstack([meal_features, no_meal_features])
    y = np.array([1] * len(meal_features) + [0] * len(no_meal_features))

    idx = np.random.RandomState(RANDOM_STATE).permutation(len(y))
    return X[idx], y[idx]


def train_classifier(file_pairs: list[tuple[str, str]]):
    """Train and return the classifier."""
    X, y = build_dataset(file_pairs)
    model = build_model()
    model.fit(X, y)
    return model


def predict_test_file(model, test_csv_path: str) -> list[int]:
    """Predict labels for a test.csv file containing N x 24 CGM windows."""
    data = pd.read_csv(test_csv_path, header=None)
    predictions = []

    for _, row in data.iterrows():
        features = extract_features(row.values)
        predictions.append(0 if features is None else int(model.predict([features])[0]))

    return predictions
