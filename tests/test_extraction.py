import pandas as pd

from cgm_meal_detection.extraction import get_valid_meal_times
from cgm_meal_detection.config import CARB_COLUMN


def test_get_valid_meal_times_keeps_latest_in_rolling_cluster():
    df = pd.DataFrame({
        "datetime": pd.to_datetime([
            "2024-01-01 08:00:00",
            "2024-01-01 09:00:00",
            "2024-01-01 13:00:00",
        ]),
        CARB_COLUMN: [20, 30, 40],
    })

    valid = get_valid_meal_times(df)

    assert valid == pd.to_datetime([
        "2024-01-01 09:00:00",
        "2024-01-01 13:00:00",
    ]).tolist()
