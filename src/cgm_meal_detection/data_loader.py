"""Data loading utilities for CGM and insulin pump data."""

from __future__ import annotations

import pandas as pd

from .config import CGM_COLUMN, CARB_COLUMN


def _drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    unnamed = [col for col in df.columns if col.startswith("Unnamed")]
    return df.drop(columns=unnamed) if unnamed else df


def load_insulin(path: str) -> pd.DataFrame:
    """Load insulin pump data and return datetime + carb columns."""
    df = pd.read_csv(path, low_memory=False)
    df = _drop_unnamed_columns(df)

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        errors="coerce",
    )
    df[CARB_COLUMN] = pd.to_numeric(df[CARB_COLUMN], errors="coerce")

    return df[["datetime", CARB_COLUMN]].dropna().sort_values("datetime")


def load_cgm(path: str) -> pd.DataFrame:
    """Load CGM data and return datetime + glucose columns."""
    df = pd.read_csv(path, low_memory=False)
    df = _drop_unnamed_columns(df)

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        errors="coerce",
    )
    df[CGM_COLUMN] = pd.to_numeric(df[CGM_COLUMN], errors="coerce")

    return df[["datetime", CGM_COLUMN]].dropna().sort_values("datetime")
