from __future__ import annotations

import streamlit as st


def header() -> None:
    st.markdown(
        """
        <div class="app-header">
          <span class="eyebrow">Projeto de dados &middot; Classifica&ccedil;&atilde;o bin&aacute;ria</span>
          <h1>Risco de cr&eacute;dito: quem vai deixar de pagar?</h1>
          <p class="subtitle">
            Da auditoria de qualidade &agrave; compara&ccedil;&atilde;o de modelos &mdash; Regress&atilde;o Logistica e
            Random Forest com valida&ccedil;&atilde;o cruzada estratificada, importa&ccedil;&atilde;o por permuta&ccedil;&atilde;o e
            diagn&oacute;stico por subgrupo.
          </p>
          <span class="header-hint">Exibindo resultados de refer&ecirc;ncia do credit_risk_dataset</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def reevaluate_button() -> bool:
    """Botão para reavaliar a base atual e regenerar ``analysis_results.json``.

    Retorna ``True`` quando o usuário clica no botão.
    """
    col_button, col_hint = st.columns([1, 3])
    with col_button:
        clicked = st.button("Avaliar base atual", key="avaliar_base_atual")
    with col_hint:
        st.markdown(
            '<span class="header-hint">Reavalia a base atual e regrava '
            "analysis_results.json</span>",
            unsafe_allow_html=True,
        )
    return bool(clicked)


def kpi_grid(payload: dict) -> None:
    dataset = payload["dataset"]
    quality = payload["quality"]
    models_test = payload["models_test"]
    best_model = payload["best_model"]
    split = payload["split"]

    total_rows = dataset["rows"]
    n_cols = dataset["columns"]
    class_dist = payload["class_distribution"]
    total = sum(class_dist.values())
    pos_rate = (class_dist.get("1", 0) / total * 100) if total else 0.0
    n_positive = int(class_dist.get("1", 0))
    best_roc = models_test[best_model]["roc_auc"] if best_model in models_test else 0.0
    best_recall = models_test[best_model]["recall"] if best_model in models_test else 0.0
    test_rows = split["test_rows"]
    test_rows_text = f"{test_rows:,}".replace(",", ".")

    cards = [
        {
            "label": "REGISTROS",
            "value": f"{total_rows:,}".replace(",", "."),
            "sub": f"{n_cols} colunas",
        },
        {
            "label": "TAXA DE INADIMPLÊNCIA",
            "value": f"{pos_rate:.1f}%",
            "sub": f"{n_positive:,} eventos positivos".replace(",", "."),
        },
        {
            "label": "MELHOR MODELO",
            "value": f"{best_roc * 100:.1f}%",
            "sub": f"ROC-AUC &middot; {best_model}",
        },
        {
            "label": "RECALL NO TESTE",
            "value": f"{best_recall * 100:.1f}%",
            "sub": f"no limiar da política &middot; {test_rows_text} linhas de teste",
        },
    ]

    html = '<div class="kpi-grid">'
    for card in cards:
        html += (
            '<div class="kpi-card">'
            f'<div class="kpi-label">{card["label"]}</div>'
            f'<div class="kpi-value">{card["value"]}</div>'
            f'<p class="kpi-sub">{card["sub"]}</p>'
            "</div>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def section_header(num: str, title: str, subtitle: str | None = None) -> None:
    sub_html = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section">
          <div class="section-header">
            <span class="section-number">{num}</span>
            <h2 class="section-title">{title}</h2>
          </div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_card(title: str, body_html: str) -> None:
    st.markdown(
        f"""
        <div class="info-card">
          <div style="font-weight:700; font-size:0.85rem; text-transform:uppercase;
                      letter-spacing:0.06em; color:var(--text-muted); margin-bottom:10px;">
            {title}
          </div>
          {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )