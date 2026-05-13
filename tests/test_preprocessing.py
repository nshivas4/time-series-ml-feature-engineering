import numpy as np

from cgm_meal_detection.preprocessing import clean_window


def test_clean_window_interpolates_missing_values():
    window = np.arange(24, dtype=float)
    window[5] = np.nan

    cleaned = clean_window(window)

    assert cleaned is not None
    assert len(cleaned) == 24
    assert not np.isnan(cleaned).any()


def test_clean_window_rejects_high_missing_ratio():
    window = np.arange(24, dtype=float)
    window[:11] = np.nan

    assert clean_window(window) is None
