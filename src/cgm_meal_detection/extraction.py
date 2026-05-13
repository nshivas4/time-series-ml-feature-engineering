"""Meal and no-meal window extraction logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CGM_COLUMN, CARB_COLUMN, WINDOW_SIZE
from .data_loader import load_cgm, load_insulin


def get_all_meal_times(insulin_df: pd.DataFrame) -> list[pd.Timestamp]:
    """Return all meal timestamps where carb input is positive."""
    return insulin_df.loc[insulin_df[CARB_COLUMN] > 0, "datetime"].tolist()


def get_valid_meal_times(insulin_df: pd.DataFrame) -> list[pd.Timestamp]:
    """Keep the latest meal in each rolling two-hour meal cluster."""
    meal_times = get_all_meal_times(insulin_df)
    valid = []
    i = 0

    while i < len(meal_times):
        current = meal_times[i]
        j = i + 1

        while j < len(meal_times) and meal_times[j] < current + pd.Timedelta(hours=2):
            current = meal_times[j]
            j += 1

        valid.append(current)
        i = j

    return valid


def build_cgm_series(cgm_df: pd.DataFrame) -> pd.Series:
    """Build a 5-minute CGM time series."""
    s = cgm_df.set_index("datetime")[CGM_COLUMN].sort_index()
    return s.resample("5min").mean()


def extract_window(cgm_series: pd.Series, start_time: pd.Timestamp, points: int = WINDOW_SIZE) -> np.ndarray:
    """Extract a fixed-length CGM window using nearest timestamp matching."""
    timestamps = pd.date_range(start=start_time, periods=points, freq="5min")
    return cgm_series.reindex(
        timestamps,
        method="nearest",
        tolerance=pd.Timedelta("2min"),
    ).to_numpy(dtype=float)


def has_meal(meal_times: list[pd.Timestamp], start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """Return whether a meal occurs inside a candidate window."""
    return any(start <= t <= end for t in meal_times)


def extract_data(cgm_path: str, insulin_path: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract meal and no-meal windows from one subject's CGM/insulin files."""
    cgm = load_cgm(cgm_path)
    insulin = load_insulin(insulin_path)

    cgm_series = build_cgm_series(cgm)
    valid_meals = get_valid_meal_times(insulin)
    all_meals = get_all_meal_times(insulin)

    meal_windows = []
    no_meal_windows = []

    for meal_time in valid_meals:
        start = meal_time - pd.Timedelta(minutes=30)
        meal_windows.append(extract_window(cgm_series, start, WINDOW_SIZE))

    for i in range(len(valid_meals) - 1):
        start = valid_meals[i] + pd.Timedelta(hours=2)
        end_limit = valid_meals[i + 1] - pd.Timedelta(minutes=30)

        while start + pd.Timedelta(minutes=115) <= end_limit:
            end = start + pd.Timedelta(minutes=115)

            if not has_meal(all_meals, start, end):
                no_meal_windows.append(extract_window(cgm_series, start, WINDOW_SIZE))

            start += pd.Timedelta(hours=2)

    return meal_windows, no_meal_windows
