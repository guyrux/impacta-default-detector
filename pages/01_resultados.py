from __future__ import annotations

import pandas as pd
import streamlit as st

from default_detector.analysis import get_project_root
from default_detector.app.common import inject_css
from default_detector.app.results import (
    header,
    info_card,
    kpi_grid,
    reevaluate_button,
    section_header,
)
from default_detector.app.results_data import ensure_payload, regenerate_payload
from default_detector.charts import (
    plot_acceptance_curve,
    plot_categorical_rates,
    plot_cv_summary,
    plot_metrics_radar,
    plot_null_ablation,
    plot_numeric_correlation,
    plot_oot_auc,
    plot_permutation_importance,
    plot_subgroup_diagnostics,
    plot_target_distribution,
)

ROOT = get_project_root()
JSON_PATH = ROOT / "artifacts" / "analysis_results.json"


def main() -> None:
    st.set_page_config(page_title="Resultados — Data Avengers", layout="wide")
    inject_css(ROOT)

    payload = ensure_payload(ROOT, JSON_PATH)

    header()
    if reevaluate_button():
        payload = regenerate_payload(ROOT, JSON_PATH)
        st.success("Análise refeita e analysis_results.json atualizado.")
    kpi_grid(payload)

    # ------------------------------------------------------------------
    # 01 Qualidade dos dados
    # ------------------------------------------------------------------
    section_header("01", "Qualidade dos dados",
                   "Ausentes, duplicados, regras de valida&ccedil;&atilde;e e outliers pelo crit&eacute;rio IQR (1,5&times;).")

    quality = payload["quality"]
    invalid = quality["invalid"]
    col_na_total = sum(quality["missing"].values())

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        info_card("VALORES AUSENTES",
                  f'<div style="font-size:2.2rem; font-weight:800; color:var(--text-main);">{col_na_total}</div>'
                  '<div style="color:var(--text-muted); font-size:0.8rem;">total de c&eacute;lulas vazias</div>')
    with c2:
        regras_html = ""
        for k, v in invalid.items():
            nome = k.replace("_", " ").title()
            regras_html += f'<div style="display:flex; justify-content:space-between; font-size:0.85rem; margin:3px 0;">'
            regras_html += f'<span style="color:var(--text-muted)">{nome}</span>'
            regras_html += f'<span class="tag tag-ok">ok</span></div>'
        info_card("REGRAS DE VALIDAÇÃO", regras_html)
    with c3:
        outliers = payload["outliers_iqr"]
        total_out = sum(o["count"] for o in outliers.values())
        info_card("OUTLIERS (IQR) POR VARIÁVEL",
                  f'<div style="font-size:2.2rem; font-weight:800; color:var(--text-main);">{total_out}</div>'
                  '<div style="color:var(--text-muted); font-size:0.8rem;">registros fora do intervalo 1,5&times; IQR</div>')

    st.divider()

    # ------------------------------------------------------------------
    # 02 Análise exploratória
    # ------------------------------------------------------------------
    section_header("02", "An&aacute;lise explorat&oacute;ria",
                   "Como o alvo se distribui e quais vari&aacute;veis se movem com ele.")

    col_donut, col_corr = st.columns([1, 1.4])
    with col_donut:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("Distribui&ccedil;&atilde;o do alvo")
        fig = plot_target_distribution(payload["class_distribution"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_corr:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("Correla&ccedil;&atilde;o de Pearson com o alvo")
        fig = plot_numeric_correlation(payload["numeric_correlations_with_target"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**Taxa de inadimpl&ecirc;ncia por categoria**")
    chips = [
        ("classifica&ccedil;&atilde;o do empr&eacute;stimo", "classifica&ccedil;&atilde;o do empr&eacute;stimo"),
        ("tipo de propriedade da resid&e^ncia", "tipo de propriedade da resid&e^ncia"),
        ("finalidade do empr&eacute;stimo", "finalidade do empr&eacute;stimo"),
        ("hist&oacute;rico de inadimpl&ecirc;ncia no cadastro de cr&eacute;dito", "hist&oacute;rico de inadimpl&ecirc;ncia no cadastro de cr&eacute;dito"),
    ]
    chip_html = ""
    for _, label in chips:
        chip_html += f'<span class="tag tag-chip">{label}</span>'
    st.markdown(f'<div style="margin-bottom:14px;">{chip_html}</div>', unsafe_allow_html=True)

    st.markdown("<div class='info-card'>", unsafe_allow_html=True)
    fig = plot_categorical_rates(payload["target_rates_by_category"])
    st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Vermelho = acima da taxa m&eacute;ria (21,8%).")

    st.divider()

    # ------------------------------------------------------------------
    # 03 Modelagem
    # ------------------------------------------------------------------
    section_header("03", "Modelagem",
                   "Split 80%/20% estratificado &middot; random_state=42 &middot; StratifiedKFold (5).")

    col_radar, col_cv = st.columns([1, 1.2])
    with col_radar:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("M&eacute;tricas no conjunto de teste (limiar da pol&iacute;tica)")
        fig = plot_metrics_radar(payload["models_test"], payload["best_model"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_cv:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("Valida&ccedil;&atilde;o cruzada (m&eacute;dia &plusmn; desvio; limiar por fold)")
        fig = plot_cv_summary(payload["models_cv"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # Tabela comparativa
    models_test = payload["models_test"]
    best_model = payload["best_model"]
    rows_html = ""
    metric_pt = {
        "accuracy": "Acur&aacute;cia",
        "precision": "Precis&atilde;o",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
        "average_precision": "AP",
    }
    for met_key, met_label in metric_pt.items():
        v_lr = models_test["Regressão Logística"][met_key]
        v_rf = models_test["Random Forest"][met_key]
        cls_lr = "font-weight:700; color:var(--text-main);" if best_model == "Regressão Logística" else ""
        cls_rf = "font-weight:700; color:var(--text-main);" if best_model == "Random Forest" else ""
        rows_html += (
            f"<tr>"
            f"<td style='padding:8px 6px; color:var(--text-muted); font-size:0.88rem;'>{met_label}</td>"
            f"<td style='padding:8px 6px; {cls_lr}'>{v_lr}</td>"
            f"<td style='padding:8px 6px; {cls_rf}'>{v_rf}</td>"
            f"</tr>"
        )
    threshold_lr = models_test["Regressão Logística"].get("threshold")
    threshold_rf = models_test["Random Forest"].get("threshold")
    threshold_lr_text = f"{threshold_lr:.3f}" if threshold_lr is not None else "&mdash;"
    threshold_rf_text = f"{threshold_rf:.3f}" if threshold_rf is not None else "&mdash;"
    rows_html += (
        f"<tr>"
        f"<td style='padding:8px 6px; color:var(--text-muted); font-size:0.88rem;'>Limiar da pol&iacute;tica</td>"
        f"<td style='padding:8px 6px; {cls_lr}'>{threshold_lr_text}</td>"
        f"<td style='padding:8px 6px; {cls_rf}'>{threshold_rf_text}</td>"
        f"</tr>"
    )
    st.markdown(
        f"""
        <div class="info-card">
          <div style="font-weight:700; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.06em;
                      color:var(--text-muted); margin-bottom:10px;">Tabela comparativa</div>
          <table style="width:100%; border-collapse:collapse;">
            <thead>
              <tr>
                <th style="text-align:left; padding:8px 6px; color:var(--text-muted); font-size:0.8rem;
                           text-transform:uppercase; letter-spacing:0.05em; border-bottom:1px solid var(--border);">M&eacute;trica</th>
                <th style="text-align:left; padding:8px 6px; color:var(--text-muted); font-size:0.8rem;
                           text-transform:uppercase; letter-spacing:0.05em; border-bottom:1px solid var(--border);">Regress&atilde;o Log&iacute;stica</th>
                <th style="text-align:left; padding:8px 6px; color:var(--text-muted); font-size:0.8rem;
                           text-transform:uppercase; letter-spacing:0.05em; border-bottom:1px solid var(--border);">Random Forest</th>
              </tr>
            </thead>
            <tbody>
              {rows_html}
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Métricas dependentes de limiar calculadas no limiar da política de 7% "
        "de cada modelo; ROC-AUC e AP não dependem de limiar."
    )

    # Matriz de confusão (melhor modelo)
    cm = models_test[best_model]["confusion_matrix"]
    st.markdown("<div class='info-card'>", unsafe_allow_html=True)
    st.markdown("Matriz de confus&atilde;o no limiar da pol&iacute;tica")
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    st.markdown(
        f"""
        <div style="display:flex; gap:12px; margin-top:12px;">
          <div style="flex:1; background:#cbd5e1; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:0.8rem; color:var(--text-muted);">Real 0 &middot; Previsto 0</div>
            <div style="font-size:1.8rem; font-weight:800; color:var(--accent-teal-dark);">{tn:,}</div>
            <div style="font-size:0.75rem; color:var(--text-muted);">VN</div>
          </div>
          <div style="flex:1; background:#fef2f2; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:0.8rem; color:var(--text-muted);">Real 0 &middot; Previsto 1</div>
            <div style="font-size:1.8rem; font-weight:800; color:var(--accent-red);">{fp:,}</div>
            <div style="font-size:0.75rem; color:var(--text-muted);">FP</div>
          </div>
        </div>
        <div style="display:flex; gap:12px; margin-top:8px;">
          <div style="flex:1; background:#fef2f2; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:0.8rem; color:var(--text-muted);">Real 1 &middot; Previsto 0</div>
            <div style="font-size:1.8rem; font-weight:800; color:var(--accent-red);">{fn:,}</div>
            <div style="font-size:0.75rem; color:var(--text-muted);">FN</div>
          </div>
          <div style="flex:1; background:#e0f2fe; border-radius:8px; padding:16px; text-align:center;">
            <div style="font-size:0.8rem; color:var(--text-muted);">Real 1 &middot; Previsto 1</div>
            <div style="font-size:1.8rem; font-weight:800; color:var(--accent-teal-dark);">{tp:,}</div>
            <div style="font-size:0.75rem; color:var(--text-muted);">VP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ------------------------------------------------------------------
    # 04 Validação fora da distribuição
    # ------------------------------------------------------------------
    section_header(
        "04",
        "Validação fora da distribuição",
        "Treino nas faixas antigas de tempo de histórico de crédito e teste nas faixas "
        "mais longas &mdash; proxy temporal, não passagem real do tempo.",
    )

    oot = payload.get("oot_validation")
    if not oot:
        st.info("Regenere a análise para calcular a validação fora da distribuição.")
    else:
        col_oot_chart, col_oot_table = st.columns([1.15, 1])
        with col_oot_chart:
            st.markdown("<div class='info-card'>", unsafe_allow_html=True)
            st.plotly_chart(plot_oot_auc(oot), width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
        with col_oot_table:
            rows = []
            for fold in oot["folds"]:
                rows.append(
                    {
                        "Fold": str(fold["fold"]),
                        "Treino (histórico)": (
                            f"{int(fold['train_min'])}–{int(fold['train_max'])}"
                        ),
                        "Teste (histórico)": (
                            f"{int(fold['test_min'])}–{int(fold['test_max'])}"
                        ),
                        "AUC Logística": fold["models"]["Regressão Logística"][
                            "roc_auc"
                        ],
                        "AUC Random Forest": fold["models"]["Random Forest"][
                            "roc_auc"
                        ],
                    }
                )
            holdout = oot["holdout"]
            rows.append(
                {
                    "Fold": "Holdout",
                    "Treino (histórico)": (
                        f"{int(holdout['train_min'])}–{int(holdout['train_max'])}"
                    ),
                    "Teste (histórico)": (
                        f"{int(holdout['test_min'])}–{int(holdout['test_max'])}"
                    ),
                    "AUC Logística": holdout["models"]["Regressão Logística"][
                        "roc_auc"
                    ],
                    "AUC Random Forest": holdout["models"]["Random Forest"]["roc_auc"],
                }
            )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "O holdout usa "
            f"{holdout['train_fraction']:.1%} da base no treino. "
            "A variável de histórico é correlacionada com a idade, então o teste "
            "mede a extrapolação para outro perfil de cliente, e não o tempo."
        )

    st.divider()

    # ------------------------------------------------------------------
    # 05 Política de aceite
    # ------------------------------------------------------------------
    section_header(
        "05",
        "Política de aceite",
        "Meta por apetite de risco: até 7% de inadimplência entre os aceitos.",
    )

    acceptance = payload.get("acceptance")
    if not acceptance:
        st.info("Regenere a análise para calcular a política de aceite.")
    else:
        maximum = acceptance["test"]["max_acceptance"]
        if maximum.get("met"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric(
                    "Aceite máximo (teste)",
                    f"{maximum['realized_acceptance_rate']:.0%}",
                )
            with c2:
                st.metric(
                    "Inadimplência entre aceitos",
                    f"{maximum['bad_rate_accepted']:.1%}",
                )
            with c3:
                st.metric(
                    "Inadimplentes rejeitados",
                    f"{maximum['rejected_bad_recall']:.1%}",
                )
            with c4:
                st.metric("Limiar de corte", f"{maximum['threshold']:.3f}")

        target_rate = int(
            round(float(maximum.get("realized_acceptance_rate", 0.8)) * 100)
        )
        selected_rate = (
            st.slider(
                "Taxa de aceite simulada",
                min_value=50,
                max_value=100,
                value=max(50, min(100, target_rate)),
                step=1,
                format="%d%%",
            )
            / 100.0
        )
        curve = acceptance["test"]["curve"]
        selected = min(
            curve,
            key=lambda row: abs(
                float(row["requested_acceptance_rate"]) - selected_rate
            ),
        )

        col_curve, col_selected = st.columns([1.25, 1])
        with col_curve:
            st.markdown("<div class='info-card'>", unsafe_allow_html=True)
            st.plotly_chart(
                plot_acceptance_curve(acceptance, selected_rate=selected_rate),
                width="stretch",
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with col_selected:
            st.metric("Taxa de aceite", f"{selected['realized_acceptance_rate']:.0%}")
            st.metric(
                "Inadimplência entre aceitos",
                f"{selected['bad_rate_accepted']:.2%}",
            )
            st.metric(
                "Inadimplentes rejeitados",
                f"{selected['rejected_bad_recall']:.1%}",
            )
            profit = selected.get("profit", {})
            if profit:
                st.metric(
                    "Lucro no cenário LGD 60%",
                    f"R$ {float(profit.get('0.6', 0)):,.0f}".replace(",", "."),
                )

        cv_report = acceptance["cv"].get(acceptance["test"]["model"], {})
        oot_report = acceptance.get("oot", {})
        checks = []
        if cv_report:
            checks.append(
                "todos os folds da CV respeitam a meta"
                if cv_report["target_met_all_folds"]
                else "a meta não é respeitada em todos os folds da CV"
            )
        if oot_report:
            checks.append(
                "todos os folds e o holdout fora da distribuição respeitam a meta"
                if oot_report.get("target_met_all_folds")
                and oot_report.get("target_met_holdout")
                else "a meta não é respeitada em algum corte fora da distribuição"
            )
        if checks:
            st.caption("Verificação da meta: " + "; ".join(checks) + ".")

    st.divider()

    # ------------------------------------------------------------------
    # 06 Flags de valores ausentes
    # ------------------------------------------------------------------
    section_header(
        "06",
        "Flags de valores ausentes",
        "A ausência de tempo de emprego é informativa; a ausência da taxa de juros "
        "quase não muda a inadimplência.",
    )

    missing_target_rate = quality.get("missing_target_rate", {})
    ablation = payload.get("null_flag_ablation")
    if missing_target_rate:
        rate_rows = [
            {
                "Coluna": column,
                "Nulos": values["missing_count"],
                "% nulos": values["missing_pct"],
                "Inadimplência com nulo": values["target_rate_with_missing"],
                "Inadimplência sem nulo": values["target_rate_without_missing"],
                "Diferença": values["difference"],
            }
            for column, values in missing_target_rate.items()
        ]
        st.dataframe(
            pd.DataFrame(rate_rows),
            width="stretch",
            hide_index=True,
        )

    if ablation:
        metric_labels = {
            "ROC-AUC": "roc_auc",
            "AP": "average_precision",
            "F1": "f1",
            "Recall": "recall",
            "Precisão": "precision",
        }
        selected_label = st.selectbox(
            "Métrica da ablação", list(metric_labels), index=0
        )
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.plotly_chart(
            plot_null_ablation(ablation, metric_labels[selected_label]),
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            "As flags são criadas dentro do pipeline. A ablação usa a mesma "
            "divisão de teste e o mesmo StratifiedKFold."
        )
    else:
        st.info("Regenere a análise para calcular a ablação das flags.")

    st.divider()

    # ------------------------------------------------------------------
    # 07 Explicabilidade e equidade
    # ------------------------------------------------------------------
    section_header("07", "Explicabilidade e equidade",
                   "Import&acirc;ncia por permuta&ccedil;&atilde;o (queda no ROC-AUC) e diagn&oacute;stico por subgrupo &mdash; Random Forest.")

    col_imp, col_sub = st.columns([1, 1.2])
    with col_imp:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("Top 10 vari&aacute;veis por importa&ccedil;&atilde;o")
        fig = plot_permutation_importance(payload["permutation_importance"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_sub:
        st.markdown("<div class='info-card'>", unsafe_allow_html=True)
        st.markdown("Diagn&oacute;stico por subgrupo")
        chip_html = ""
        for label in ["classifica&ccedil;&atilde;o do empr&eacute;stimo",
                      "tipo de propriedade da resid&e^ncia",
                      "hist&oacute;rico de inadimpl&ecirc;ncia no cadastro de cr&eacute;dito"]:
            chip_html += f'<span class="tag tag-chip">{label}</span>'
        st.markdown(f'<div style="margin-bottom:10px;">{chip_html}</div>', unsafe_allow_html=True)
        fig = plot_subgroup_diagnostics(payload["subgroup_diagnostics"])
        st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Recall no limiar da política; desigualdade entre grupos indica onde o modelo deixa passar mais inadimplentes.")

    st.divider()

    # ------------------------------------------------------------------
    # 08 Leitura do cientista
    # ------------------------------------------------------------------
    section_header("08", "Leitura do cientista", "Conclus&otilde;es e pr&oacute;ximos passos.")

    col_sinal, col_modelo, col_passos = st.columns([1, 1, 1])
    with col_sinal:
        info_card("Sinal",
                  "Comprometimento de renda, taxa de juros e grade do empr&eacute;stimo concentram o risco. "
                  "Locat&aacute;rios (RENT) e grades D&ndash;G s&atilde;o os segmentos cr&iacute;ticos.")
    with col_modelo:
        info_card("Modelo",
                  "Random Forest lidera em ROC-AUC com baixa vari&acirc;ncia na CV &mdash; est&aacute;vel. "
                  "&Arvores captam intera&ccedil;&otilde;es n&atilde;o lineares que a log&iacute;stica perde.")
    with col_passos:
        info_card("Pr&oacute;ximos passos",
                  "Ajustar o limiar pelo custo de FN vs FP, calibrar probabilidades, "
                  "testar HistGradientBoosting (j&aacute; importado) e monitorar drift.")


if __name__ == "__main__":
    main()
