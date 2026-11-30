from __future__ import annotations

from pathlib import Path

import streamlit as st

from default_detector.analysis import (
    load_credit_dataset,
    save_model,
    train_best_pipeline,
)


def header() -> None:
    st.markdown(
        """
        <div class="app-header">
          <span class="eyebrow">Projeto de dados &middot; Infer&ecirc;ncia</span>
          <h1>Infer&ecirc;ncia a partir de um registro</h1>
          <p class="subtitle">
            Selecione um registro da base por ID e obtenha a predi&ccedil;&atilde;o de
            `status do empr&eacute;stimo` (classe 1 = evento positivo), usando o modelo salvo em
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