from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from default_detector.analysis import ensure_id_column, load_credit_dataset


def load_data_with_id(root: Path) -> pd.DataFrame:
    df = load_credit_dataset(root)
    return ensure_id_column(df)


def predict_record(pipeline: Any, record: pd.DataFrame) -> tuple[int, float]:
    """Retorna (classe prevista, probabilidade da classe positiva)."""
    features = record.drop(columns=["id"], errors="ignore")
    prediction = int(pipeline.predict(features)[0])
    probability = float(pipeline.predict_proba(features)[:, 1][0])
    return prediction, probability