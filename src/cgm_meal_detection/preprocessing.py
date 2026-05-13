"""Preprocessing utilities for fixed-length CGM windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WINDOW_SIZE, MISSING_VALUE_THRESHOLD


def clean_window(values) -> np.ndarray | None:
    """Clean one CGM window using missing-value thresholding and interpolation."""
    x = np.asarray(values, dtype=float)

    if len(x) != WINDOW_SIZE:
        return None

    if np.isnan(x).sum() / len(x) > MISSING_VALUE_THRESHOLD:
        return None

    x = pd.Series(x).interpolate(limit_direction="both").bfill().ffill().to_numpy()

    if np.isnan(x).any():
        return None

    return x
