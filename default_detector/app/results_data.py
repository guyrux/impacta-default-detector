from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from default_detector.analysis import (
    build_analysis_payload,
    load_credit_dataset,
    save_analysis_payload,
)


def ensure_payload(root: Path, json_path: Path) -> dict[str, Any]:
    """Garante que o payload JSON exista e seja válido, gerando-o quando ausente
    ou corrompido."""
    needs_generation = not json_path.exists()
    if not needs_generation:
        try:
            with json_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            needs_generation = True

    if needs_generation:
        return regenerate_payload(root, json_path)
    return {}


def regenerate_payload(root: Path, json_path: Path) -> dict[str, Any]:
    """Reavalia a base atual (CSV) e regrava ``analysis_results.json``.

    Recalcula todas as métricas/estatísticas do payload. Os modelos treinados
    durante a análise servem apenas ao cálculo das métricas e não são
    persistidos (o modelo de inferência não é alterado).
    """
    with st.spinner("Reavaliando a base atual (pode demorar)..."):
        df = load_credit_dataset(root)
        payload = build_analysis_payload(df, root)
        save_analysis_payload(payload, root, json_path)
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
