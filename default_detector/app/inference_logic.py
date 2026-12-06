from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from default_detector.analysis import (
    CAT_COLUMNS,
    NUM_COLUMNS,
    ensure_id_column,
    load_credit_dataset,
)

MISSING_LABEL = "Não informado"
OPTIONAL_NUMERIC_COLUMNS = ("tempo de emprego", "taxa de juros do empréstimo")
ACCEPTED = "aceito"
REJECTED = "recusado"

NUMERIC_RULES: dict[str, tuple[Any, str]] = {
    "idade": (lambda value: value > 0, "deve ser maior que zero"),
    "renda": (lambda value: value > 0, "deve ser maior que zero"),
    "tempo de emprego": (lambda value: value >= 0, "não pode ser negativo"),
    "valor do empréstimo": (lambda value: value > 0, "deve ser maior que zero"),
    "taxa de juros do empréstimo": (
        lambda value: value > 0,
        "deve ser maior que zero",
    ),
    "Percentual da renda comprometido com o empréstimo": (
        lambda value: 0 <= value <= 1,
        "deve estar entre 0 e 1",
    ),
    "Tempo de histórico de crédito": (
        lambda value: value >= 0,
        "não pode ser negativo",
    ),
}


def load_data_with_id(root: Path) -> pd.DataFrame:
    df = load_credit_dataset(root)
    return ensure_id_column(df)


def predict_record(
    pipeline: Any,
    record: pd.DataFrame,
    threshold: float,
) -> tuple[int, float]:
    """Retorna (classe prevista, probabilidade) usando o limiar informado.

    A classe 1 (inadimplente) é atribuída quando a probabilidade supera o
    limiar; é o complemento de ``apply_policy`` (aceita se ``prob <= limiar``).
    """
    features = record.drop(columns=["id"], errors="ignore")
    probability = float(pipeline.predict_proba(features)[:, 1][0])
    prediction = int(probability > float(threshold))
    return prediction, probability


def format_display_value(value: Any) -> Any:
    """Troca valores ausentes pelo rótulo legível na interface."""
    return MISSING_LABEL if pd.isna(value) else value


def build_record(values: dict[str, Any]) -> pd.DataFrame:
    """Monta um registro de entrada com todas as colunas esperadas pelo modelo."""
    ordered = {column: values.get(column) for column in NUM_COLUMNS + CAT_COLUMNS}
    return pd.DataFrame([ordered])


def validate_record(record: pd.DataFrame) -> list[str]:
    """Valida um registro de entrada usando as mesmas regras da análise."""
    if record.empty:
        return ["Registro vazio."]

    problems: list[str] = []
    row = record.iloc[0]
    for column, (rule, message) in NUMERIC_RULES.items():
        if column not in record.columns:
            problems.append(f"Coluna ausente: {column}.")
            continue
        value = row[column]
        if pd.isna(value):
            if column not in OPTIONAL_NUMERIC_COLUMNS:
                problems.append(f"{column}: {message}.")
            continue
        if not rule(float(value)):
            problems.append(f"{column}: {message}.")

    for column in CAT_COLUMNS:
        if column not in record.columns or pd.isna(row[column]):
            problems.append(f"Coluna ausente: {column}.")

    return problems


def apply_policy(probability: float, threshold: float) -> str:
    """Aceita o pedido quando a probabilidade não supera o limiar de corte."""
    return ACCEPTED if float(probability) <= float(threshold) else REJECTED
