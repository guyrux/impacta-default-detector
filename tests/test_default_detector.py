import importlib

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")


def _synthetic_frame(blocks: int = 12, block_size: int = 20) -> pd.DataFrame:
    """Base sintética com todas as colunas do projeto e blocos de histórico."""
    records = []
    for block in range(blocks):
        for index in range(block_size):
            records.append(
                {
                    "idade": 25 + block,
                    "renda": 3000.0 + 100 * index,
                    "tempo de emprego": float(index % 5),
                    "valor do empréstimo": 5000.0 + 100 * index,
                    "taxa de juros do empréstimo": 10.0 + block * 0.5,
                    "Percentual da renda comprometido com o empréstimo": 0.2,
                    "Tempo de histórico de crédito": block + 1,
                    "tipo de propriedade da residência": (
                        "CASA" if index % 2 else "ALUGUEL"
                    ),
                    "finalidade do empréstimo": (
                        "PESSOAL" if index % 2 else "EDUCACAO"
                    ),
                    "classificação do empréstimo": "A" if index % 2 else "B",
                    "histórico de inadimplência no cadastro de crédito": (
                        "N" if index % 2 else "Y"
                    ),
                    "status do empréstimo": index % 2,
                }
            )
    return pd.DataFrame(records)


def test_analysis_module_exposes_main_and_is_import_safe():
    module = importlib.import_module("default_detector.analyze_python")

    assert callable(getattr(module, "main", None))
    assert "df" not in module.__dict__
    assert "results" not in module.__dict__


def test_build_preprocessor_creates_missing_flags():
    from default_detector.analysis import build_preprocessor

    df = _synthetic_frame(blocks=2, block_size=10)
    df.loc[0, "tempo de emprego"] = np.nan
    df.loc[1, "taxa de juros do empréstimo"] = np.nan

    preprocessor = build_preprocessor(add_indicator=True)
    preprocessor.fit(df)

    imputer = preprocessor.named_transformers_["num"].named_steps["imp"]
    assert sorted(imputer.indicator_.features_.tolist()) == [2, 4]

    without_flags = build_preprocessor(add_indicator=False)
    without_flags.fit(df)
    assert (
        getattr(
            without_flags.named_transformers_["num"].named_steps["imp"],
            "indicator_",
            None,
        )
        is None
    )


def test_distribution_shift_validation_keeps_values_disjoint():
    from default_detector.analysis import distribution_shift_validation

    df = _synthetic_frame()
    result = distribution_shift_validation(
        df,
        n_splits=3,
        estimators={"Regressão Logística": LogisticRegression(max_iter=500)},
    )

    assert len(result["folds"]) == 3
    for fold in result["folds"]:
        assert fold["train_max"] < fold["test_min"]
        assert fold["train_rows"] > 0
        assert fold["test_rows"] > 0
        assert fold["train_rows"] + fold["test_rows"] <= len(df)
    holdout = result["holdout"]
    assert holdout["train_max"] < holdout["test_min"]


def test_acceptance_curve_hits_requested_rate():
    from default_detector.analysis import acceptance_curve

    probabilities = np.linspace(0.0, 1.0, 1000, endpoint=False)
    y_true = (probabilities > 0.7).astype(int)

    curve = acceptance_curve(y_true, probabilities, rates=(0.6, 0.8))

    for row, requested in zip(curve, (0.6, 0.8)):
        assert row["realized_acceptance_rate"] == pytest.approx(requested, abs=0.01)


def test_max_acceptance_respects_target():
    from default_detector.analysis import (
        ACCEPTANCE_RATES,
        acceptance_curve,
        max_acceptance_for_target,
    )

    probabilities = np.linspace(0.0, 1.0, 1000, endpoint=False)
    y_true = (probabilities > 0.7).astype(int)
    curve = acceptance_curve(y_true, probabilities, rates=ACCEPTANCE_RATES)

    result = max_acceptance_for_target(curve, max_bad_rate=0.07)

    assert result["met"] is True
    assert result["bad_rate_accepted"] <= 0.07
    position = next(
        index
        for index, row in enumerate(curve)
        if row["requested_acceptance_rate"] == result["acceptance_rate"]
    )
    assert curve[position + 1]["bad_rate_accepted"] > 0.07


def test_policy_threshold_matches_acceptance_policy():
    from default_detector.analysis import (
        acceptance_curve,
        max_acceptance_for_target,
        policy_threshold,
    )

    probabilities = np.linspace(0.0, 1.0, 1000, endpoint=False)
    y_true = (probabilities > 0.7).astype(int)

    threshold = policy_threshold(y_true, probabilities)
    expected = max_acceptance_for_target(
        acceptance_curve(y_true, probabilities), max_bad_rate=0.07
    )

    assert threshold == expected["threshold"]
    accepted = probabilities <= threshold
    assert y_true[accepted].mean() <= 0.07


def test_policy_threshold_none_when_target_unreachable():
    from default_detector.analysis import policy_threshold

    probabilities = np.linspace(0.0, 1.0, 100, endpoint=False)
    y_true = np.ones_like(probabilities, dtype=int)

    assert policy_threshold(y_true, probabilities) is None


def test_summarize_quality_reports_missing_target_rate():
    from default_detector.analysis import summarize_quality

    df = _synthetic_frame(blocks=2, block_size=10)
    df.loc[:9, "tempo de emprego"] = np.nan

    quality = summarize_quality(df)

    assert "tempo de emprego" in quality["missing_target_rate"]
    values = quality["missing_target_rate"]["tempo de emprego"]
    assert values["missing_count"] == 10
    assert "taxa de juros do empréstimo" not in quality["missing_target_rate"]


def test_build_analysis_payload_contains_new_sections(monkeypatch):
    import default_detector.analysis as analysis

    monkeypatch.setattr(
        analysis,
        "build_estimators",
        lambda: {"Regressão Logística": LogisticRegression(max_iter=500)},
    )

    payload = analysis.build_analysis_payload(_synthetic_frame())

    assert "null_flag_ablation" in payload
    assert "oot_validation" in payload
    assert "acceptance" in payload
    assert payload["acceptance"]["test"]["curve"]
    assert payload["oot_validation"]["folds"]
    assert "threshold" in payload["models_test"]["Regressão Logística"]
    assert "threshold" in payload["models_cv"]["Regressão Logística"]


def test_plot_target_distribution_uses_percentage_labels(monkeypatch):
    from default_detector import plots

    df = pd.DataFrame({plots.TARGET_COLUMN: [0, 0, 1, 1, 1]})
    captured = {}

    original_subplots = plots.plt.subplots

    def fake_subplots(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        original_text = ax.text

        def wrapped_text(*text_args, **text_kwargs):
            captured.setdefault("labels", []).append(text_args[2])
            return original_text(*text_args, **text_kwargs)

        ax.text = wrapped_text
        return fig, ax

    monkeypatch.setattr(plots.plt, "subplots", fake_subplots)

    plots.plot_target_distribution(df)

    assert len(captured["labels"]) == 2
    assert all(label.endswith("%") for label in captured["labels"])
    assert [float(label.rstrip("%")) for label in captured["labels"]] == pytest.approx(
        [40.0, 60.0]
    )
