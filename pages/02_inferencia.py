from __future__ import annotations

import pandas as pd
import streamlit as st

from default_detector.analysis import (
    CAT_COLUMNS,
    NUM_COLUMNS,
    TARGET_COLUMN,
    get_model_dir,
    get_project_root,
    load_model,
)
from default_detector.app.common import inject_css
from default_detector.app.inference import ensure_model, header, record_form
from default_detector.app.inference_logic import (
    ACCEPTED,
    apply_policy,
    build_record,
    format_display_value,
    load_data_with_id,
    predict_record,
    validate_record,
)
from default_detector.app.results_data import ensure_payload

ROOT = get_project_root()
MODEL_PATH = get_model_dir(ROOT) / "best_model.joblib"
JSON_PATH = ROOT / "artifacts" / "analysis_results.json"


def main() -> None:
    st.set_page_config(page_title="Inferência — Data Avengers", layout="wide")
    inject_css(ROOT)

    header()

    ensure_model(ROOT, MODEL_PATH)

    df = load_data_with_id(ROOT)

    # ---------------------------------------------------------------
    # Seleção do registro
    # ---------------------------------------------------------------
    st.markdown(
        """
        <div class="section">
          <div class="section-header">
            <span class="section-number"></span>
            <h2 class="section-title">Selecionar registro</h2>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    id_options = df["id"].tolist()
    selected_id = st.selectbox(
        "ID do registro",
        options=id_options,
        format_func=lambda i: f"ID {i}",
        label_visibility="collapsed",
    )

    record = df[df["id"] == selected_id]
    if record.empty:
        st.error("Registro n&atilde;o encontrado.")
        return

    record = record.iloc[0]
    pipeline = load_model()
    model_file_mtime = MODEL_PATH.stat().st_mtime
    st.caption(f"Modelo carregado de: `{MODEL_PATH}`")

    payload = ensure_payload(ROOT, JSON_PATH)
    maximum = (
        payload.get("acceptance", {})
        .get("test", {})
        .get("max_acceptance", {})
    )
    threshold = maximum.get("threshold")
    if threshold is None:
        st.warning(
            "Regenere a análise para calcular o limiar da política de aceite. "
            "A classificação e a decisão usam 0,5 como fallback."
        )
        policy_cut = 0.5
    else:
        policy_cut = float(threshold)

    col_registry, col_prediction = st.columns(2)
    with col_registry:
        st.markdown("**Valores do registro selecionado**")
        display_cols = [c for c in df.columns if c not in (TARGET_COLUMN, "id")]
        prediction, probability = predict_record(
            pipeline,
            pd.DataFrame([record])[display_cols],
            policy_cut,
        )
        display_df = pd.DataFrame({coluna: [record[coluna]] for coluna in display_cols}).T
        display_df.columns = ["Valor"]
        display_df["Valor"] = [
            str(format_display_value(value)) for value in display_df["Valor"]
        ]
        st.dataframe(display_df, width="stretch")

    with col_prediction:
        if prediction == 1:
            st.markdown(
                f"""
                <div class="inference-box danger">
                    <div style="font-size:0.85rem; text-transform:uppercase; letter-spacing:0.08em;
                                color:var(--text-muted); margin-bottom:6px;">Predi&ccedil;&atilde;o</div>
                    <div>🚨 Classe 1 (risco de inadimpl&ecirc;ncia / evento positivo)</div>
                    <div class="big-prob">{probability:.1%}</div>
                    <div style="font-size:0.8rem; color:var(--text-muted); margin-top:6px;">Probabilidade da classe positiva</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="inference-box success">
                    <div style="font-size:0.85rem; text-transform:uppercase; letter-spacing:0.08em;
                                color:var(--text-muted); margin-bottom:6px;">Predi&ccedil;&atilde;o</div>
                    <div>✅ Classe 0 (sem evento / baixo risco)</div>
                    <div class="big-prob">{probability:.1%}</div>
                    <div style="font-size:0.8rem; color:var(--text-muted); margin-top:6px;">Probabilidade da classe positiva</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    

    actual = record[TARGET_COLUMN]
    st.info(f"Valor real de `{TARGET_COLUMN}` na base: **{int(actual)}**")
    if threshold is None:
        st.caption(
            "Classe prevista no limiar padrão de 0,5 (política indisponível)."
        )
    else:
        st.caption(
            f"Classe prevista no limiar da política ({policy_cut:.3f}); "
            "a decisão de aceite usa o mesmo corte."
        )

    st.divider()

    # ---------------------------------------------------------------
    # Predição
    # ---------------------------------------------------------------
    st.markdown(
        """
        <div class="section">
          <div class="section-header">
            <span class="section-number"></span>
            <h2 class="section-title">Predi&ccedil;&atilde;o do modelo</h2>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.metric(
            label="Probabilidade da classe positiva (1)",
            value=f"{probability:.1%}",
        )
    with col_neg:
        st.metric(
            label="Probabilidade da classe negativa (0)",
            value=f"{1 - probability:.1%}",
        )

    st.divider()

    # ---------------------------------------------------------------
    # Novo cliente (entrada manual)
    # ---------------------------------------------------------------
    st.markdown(
        """
        <div class="section">
          <div class="section-header">
            <span class="section-number"></span>
            <h2 class="section-title">Novo cliente</h2>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if threshold is None:
        st.info(
            "O formulário de novo cliente fica disponível após regenerar a análise."
        )
    else:
        st.caption(
            "A classificação e a decisão usam o limiar "
            f"{policy_cut:.3f} da política de aceite "
            "(até 7% de inadimplência entre os aceitos). O limiar foi calculado "
            "no teste; o modelo salvo é treinado na base inteira, então a "
            "decisão é uma aproximação."
        )
        values = record_form(df)
        if values is not None:
            new_record = build_record(values)
            problems = validate_record(new_record)
            if problems:
                st.error(
                    "Corrija os valores informados:\n\n- " + "\n- ".join(problems)
                )
            else:
                new_prediction, new_probability = predict_record(
                    pipeline, new_record, policy_cut
                )
                decision = apply_policy(new_probability, policy_cut)
                col_prob, col_class, col_decision = st.columns(3)
                with col_prob:
                    st.metric(
                        "Probabilidade da classe positiva (1)",
                        f"{new_probability:.1%}",
                    )
                with col_class:
                    st.metric("Classe prevista", str(new_prediction))
                with col_decision:
                    st.metric("Decisão da política", decision)
                if decision == ACCEPTED:
                    st.success(
                        "Pedido aceito: probabilidade até o limiar da "
                        "política de 7% de inadimplência."
                    )
                else:
                    st.error(
                        "Pedido recusado: probabilidade acima do limiar da "
                        "política de 7% de inadimplência."
                    )
                display_df = pd.DataFrame(
                    {
                        column: [
                            str(format_display_value(new_record.iloc[0][column]))
                        ]
                        for column in new_record.columns
                    }
                ).T.rename(columns={0: "Valor"})
                st.dataframe(display_df, width="stretch")

    st.divider()

    with st.expander("Detalhes t&eacute;cnicos"):
        st.write("Colunas num&eacute;ricas usadas pelo modelo:", NUM_COLUMNS)
        st.write("Colunas categ&oacute;ricas usadas pelo modelo:", CAT_COLUMNS)
        st.write("Target:", TARGET_COLUMN)
        st.write("Arquivo do modelo:", str(MODEL_PATH))
        st.write(
            "Última modifica&ccedil;&atilde;o do modelo:",
            pd.Timestamp(model_file_mtime, unit="s"),
        )


if __name__ == "__main__":
    main()
