"""요금 모델의 시간 분할과 Pipeline 구성을 검증한다."""

import pandas as pd
from sklearn.compose import ColumnTransformer

from config import (
    CATEGORICAL_FEATURES,
    FARE_COMPONENT_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from modeling import build_regression_pipeline, split_by_time


def test_pipeline_contains_preprocessor_and_model() -> None:
    pipeline = build_regression_pipeline()
    assert isinstance(pipeline.named_steps["preprocessor"], ColumnTransformer)
    assert "model" in pipeline.named_steps


def test_time_split_uses_may_25_boundary() -> None:
    frame = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2026-05-24", "2026-05-25"]),
            **{column: [1.0, 1.0] for column in NUMERIC_FEATURES},
            **{column: ["1", "1"] for column in CATEGORICAL_FEATURES},
            **{column: [1.0, 1.0] for column in FARE_COMPONENT_COLUMNS},
            "total_amount": [9.0, 9.0],
            TARGET_COLUMN: [10.0, 10.0],
        }
    )
    train, test = split_by_time(frame)
    assert train["tpep_pickup_datetime"].max() < pd.Timestamp("2026-05-25")
    assert test["tpep_pickup_datetime"].min() >= pd.Timestamp("2026-05-25")
