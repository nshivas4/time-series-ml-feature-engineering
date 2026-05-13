"""Feature engineering for CGM time-series classification."""

from __future__ import annotations

import numpy as np

from .preprocessing import clean_window


def extract_features(window) -> np.ndarray | None:
    """
    Convert a 24-point CGM window into a fixed-length ML feature vector.

    Features include normalized raw signal, first derivative, summary statistics,
    trapezoidal area, FFT magnitude peaks, and second-derivative signal.
    """
    x = clean_window(window)
    if x is None:
        return None

    x_norm = x - x[0]
    d1 = np.diff(x_norm)
    d2 = np.diff(d1)

    fft_mag = np.abs(np.fft.rfft(x_norm))
    fft_sorted = np.sort(fft_mag)

    fft_second = fft_sorted[-2] if len(fft_sorted) >= 2 else 0.0
    fft_third = fft_sorted[-3] if len(fft_sorted) >= 3 else 0.0
    d2_max = np.max(d2) if len(d2) > 0 else 0.0

    summary = np.array([
        np.max(x_norm),
        np.min(x_norm),
        np.std(x_norm),
        np.max(d1),
        np.min(d1),
        np.std(d1),
        np.mean(x_norm[-6:]) - np.mean(x_norm[:6]),
        np.trapezoid(x_norm),
        fft_second,
        fft_third,
        d2_max,
    ])

    return np.concatenate([x_norm, d1, summary])
