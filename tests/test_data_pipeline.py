"""Pandas·Polars 정제 규칙의 일치 여부를 검증한다."""

import pandas as pd
import polars as pl

from config import DROPOFF_COLUMN, FARE_COMPONENT_COLUMNS, PICKUP_COLUMN, TARGET_COLUMN
from data_pipeline import clean_pandas, clean_polars, validate_cleaned_frames


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "VendorID": [1, 1, 2, 2, 2, 2],
            PICKUP_COLUMN: pd.to_datetime(
                [
                    "2026-05-01 10:00",
                    "2026-05-01 10:00",
                    "2026-05-02 11:00",
                    "2026-05-03 12:00",
                    "2026-05-04 13:00",
                    "2026-05-05 14:00",
                ]
            ),
            DROPOFF_COLUMN: pd.to_datetime(
                [
                    "2026-05-01 10:20",
                    "2026-05-01 10:20",
                    "2026-05-02 11:30",
                    "2026-05-03 15:00",
                    "2026-05-04 13:15",
                    "2026-05-05 14:15",
                ]
            ),
            "passenger_count": [1.0, 1.0, None, 2.0, 1.0, 1.0],
            "trip_distance": [3.0, 3.0, 5.0, 10.0, 2.0, 2.0],
            "RatecodeID": [1.0] * 6,
            "store_and_fwd_flag": [" N ", " N ", "Y", "N", "N", "N"],
            "PULocationID": [10, 10, 20, 30, 40, 50],
            "DOLocationID": [11, 11, 21, 31, 41, 51],
            "payment_type": [1, 1, 1, 1, 1, 6],
            **{
                column: (
                    [10.0, 10.0, 10.0, 10.0, -1.0, 10.0]
                    if column == "fare_amount"
                    else [0.0] * 6
                )
                for column in FARE_COMPONENT_COLUMNS
            },
        }
    )


def test_cleaning_removes_duplicates_and_invalid_duration() -> None:
    pandas_clean = clean_pandas(sample_frame())
    polars_clean = clean_polars(pl.from_pandas(sample_frame()))

    validate_cleaned_frames(pandas_clean, polars_clean)
    assert len(pandas_clean) == 2
    assert pandas_clean[TARGET_COLUMN].tolist() == [20.0, 30.0]
    assert pandas_clean["store_and_fwd_flag"].tolist() == ["N", "Y"]
