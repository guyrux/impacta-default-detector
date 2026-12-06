from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from default_detector.analysis import (
    CAT_COLUMNS,
    NUM_COLUMNS,
    load_credit_dataset,
    save_model,
    train_best_pipeline,
)
from default_detector.app.inference_logic import OPTIONAL_NUMERIC_COLUMNS


def header() -> None:
    st.markdown(
        """
        <div class="app-header">
          <span class="eyebrow">Projeto de dados &middot; Infer&ecirc;ncia</span>
          <h1>Infer&ecirc;ncia a partir de um registro</h1>
          <p class="subtitle">
            Selecione um registro da base por ID ou informe os dados de um novo
            cliente e obtenha a predi&ccedil;&atilde;o de `status do empr&eacute;stimo`
            (classe 1 = evento positivo), usando o modelo salvo em
            <code>models/best_model.joblib</code>.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_model(root: Path, model_path: Path) -> None:
    """Garante que o modelo joblib exista, treinando-o quando ausente."""
    if not model_path.exists():
        with st.spinner(
            "Treinando o melhor modelo e salvando em ./models/ (pode demorar)..."
        ):
            df = load_credit_dataset(root)
            pipeline = train_best_pipeline(df)
            save_model(pipeline, root)


def record_form(df: pd.DataFrame) -> dict[str, Any] | None:
    """Formulário de um novo cliente. Retorna os valores apenas ao enviar."""
    values: dict[str, Any] = {}
    with st.form("novo_cliente"):
        numeric_columns = st.columns(2)
        for index, column in enumerate(NUM_COLUMNS):
            with numeric_columns[index % 2]:
                default = float(df[column].median())
                if column in OPTIONAL_NUMERIC_COLUMNS:
                    missing = st.checkbox(
                        f"{column}: não informado",
                        key=f"missing_{column}",
                    )
                    value = st.number_input(
                        column,
                        value=default,
                        key=f"input_{column}",
                        disabled=missing,
                    )
                    values[column] = None if missing else float(value)
                else:
                    values[column] = float(
                        st.number_input(
                            column,
                            value=default,
                            key=f"input_{column}",
                        )
                    )

        st.markdown("**Variáveis categóricas**")
        categorical_columns = st.columns(2)
        for index, column in enumerate(CAT_COLUMNS):
            with categorical_columns[index % 2]:
                options = sorted(str(value) for value in df[column].dropna().unique())
                values[column] = st.selectbox(
                    column,
                    options=options,
                    key=f"select_{column}",
                )

        submitted = st.form_submit_button("Avaliar novo cliente")

    return values if submitted else None