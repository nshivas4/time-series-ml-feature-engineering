"""Model construction and persistence helpers."""

from __future__ import annotations

import pickle

from sklearn.ensemble import RandomForestClassifier

from .config import RANDOM_STATE


def build_model() -> RandomForestClassifier:
    """Create the Random Forest classifier used by the pipeline."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=6,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def save_model(model, path: str) -> None:
    """Persist a trained model to disk."""
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str):
    """Load a trained model from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)
