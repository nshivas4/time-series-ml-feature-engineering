import numpy as np

from cgm_meal_detection.feature_engineering import extract_features


def test_extract_features_returns_fixed_length_vector():
    window = np.linspace(100, 160, 24)
    features = extract_features(window)

    assert features is not None
    assert len(features) == 58


def test_extract_features_normalizes_first_value():
    window = np.linspace(100, 160, 24)
    features = extract_features(window)

    assert features[0] == 0
