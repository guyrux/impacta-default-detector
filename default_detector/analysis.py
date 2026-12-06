from __future__ import annotations

import joblib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLUMNS = [
    "idade",
    "renda",
    "tempo de emprego",
    "valor do empréstimo",
    "taxa de juros do empréstimo",
    "Percentual da renda comprometido com o empréstimo",
    "Tempo de histórico de crédito",
]

CAT_COLUMNS = [
    "tipo de propriedade da residência",
    "finalidade do empréstimo",
    "classificação do empréstimo",
    "histórico de inadimplência no cadastro de crédito",
]

TARGET_COLUMN = "status do empréstimo"

# Política de aceite definida por apetite de risco: aceitar o máximo de pedidos
# sem ultrapassar a inadimplência máxima entre os aceitos.
ACCEPTANCE_TARGET = {"max_bad_rate": 0.07}

# Cenários de perda dado o default (LGD) usados na curva de aceite.
LGD_SCENARIOS = (0.6, 1.0)

# Métricas comparadas entre o teste, a CV e a validação fora da distribuição.
EVALUATION_METRICS = ["roc_auc", "average_precision", "f1", "recall", "precision"]

# Grade fina da política de aceite (0,50 a 1,00, passo de 0,01).
ACCEPTANCE_RATES = tuple(round(0.50 + 0.01 * step, 2) for step in range(51))


def build_preprocessor(add_indicator: bool = True) -> ColumnTransformer:
    """Cria o pré-processamento comum aos modelos.

    ``add_indicator`` liga as flags de valor ausente do imputador numérico
    (criadas dentro do pipeline, sem vazamento de dados).
    """
    numeric_steps = [
        ("imp", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scale", StandardScaler()),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUM_COLUMNS),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLUMNS,
            ),
        ]
    )


def build_estimators() -> dict[str, Any]:
    """Cria instâncias novas dos modelos comparados no projeto."""
    return {
        "Regressão Logística": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


def get_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parents[1]


def load_credit_dataset(
    project_root: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> pd.DataFrame:
    root = get_project_root(project_root)
    file_path = (
        Path(csv_path)
        if csv_path is not None
        else root / "data" / "raw" / "credit_risk_dataset.csv"
    )
    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    return pd.read_csv(file_path, sep=";", encoding="utf-8-sig")


def validate_required_columns(df: pd.DataFrame) -> list[str]:
    required = NUM_COLUMNS + CAT_COLUMNS + [TARGET_COLUMN]
    return [column for column in required if column not in df.columns]


def summarize_quality(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().sum().to_dict()
    duplicates = int(df.duplicated().sum())
    invalid = {
        "idade_nao_positiva": int((df["idade"] <= 0).sum()),
        "renda_nao_positiva": int((df["renda"] <= 0).sum()),
        "tempo_emprego_negativo": int((df["tempo de emprego"] < 0).sum()),
        "valor_emprestimo_nao_positivo": int((df["valor do empréstimo"] <= 0).sum()),
        "taxa_juros_nao_positiva": int((df["taxa de juros do empréstimo"] <= 0).sum()),
        "percentual_renda_emprestimo_fora_0_1": int(
            (
                (df["Percentual da renda comprometido com o empréstimo"] < 0)
                | (df["Percentual da renda comprometido com o empréstimo"] > 1)
            ).sum()
        ),
        "historico_credito_negativo": int(
            (df["Tempo de histórico de crédito"] < 0).sum()
        ),
        "status_emprestimo_nao_binario": int((~df[TARGET_COLUMN].isin([0, 1])).sum()),
    }
    missing_target_rate: dict[str, dict[str, Any]] = {}
    for column in NUM_COLUMNS:
        mask = df[column].isna()
        if not mask.any():
            continue
        with_missing = float(df.loc[mask, TARGET_COLUMN].mean())
        without_missing = float(df.loc[~mask, TARGET_COLUMN].mean())
        missing_target_rate[column] = {
            "missing_count": int(mask.sum()),
            "missing_pct": round(float(mask.mean() * 100), 2),
            "target_rate_with_missing": round(with_missing, 4),
            "target_rate_without_missing": round(without_missing, 4),
            "difference": round(with_missing - without_missing, 4),
        }
    return {
        "missing": missing,
        "missing_target_rate": missing_target_rate,
        "duplicates": duplicates,
        "invalid": invalid,
    }


def summarize_descriptive(df: pd.DataFrame) -> dict[str, Any]:
    summary = df[NUM_COLUMNS].describe().round(4).to_dict()
    cardinality = {
        column: sorted([str(value) for value in df[column].dropna().unique().tolist()])
        for column in CAT_COLUMNS + [TARGET_COLUMN]
    }
    class_distribution = df[TARGET_COLUMN].value_counts().sort_index().to_dict()

    outliers: dict[str, dict[str, Any]] = {}
    for column in NUM_COLUMNS:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[column] < lower) | (df[column] > upper)
        outliers[column] = {
            "count": int(mask.sum()),
            "pct": round(float(mask.mean() * 100), 2),
            "lower": float(lower),
            "upper": float(upper),
        }

    rates_by_cat: dict[str, list[dict[str, Any]]] = {}
    for column in CAT_COLUMNS:
        table = df.groupby(column)[TARGET_COLUMN].agg(["count", "mean"]).round(4)
        rates_by_cat[column] = table.reset_index().to_dict(orient="records")

    corr = (
        df[NUM_COLUMNS + [TARGET_COLUMN]]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(4)
        .to_dict()
    )

    return {
        "summary": summary,
        "cardinality": cardinality,
        "class_distribution": {
            str(key): int(value) for key, value in class_distribution.items()
        },
        "outliers_iqr": outliers,
        "target_rates_by_category": rates_by_cat,
        "numeric_correlations_with_target": corr,
    }


def _evaluate_configuration(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
    *,
    add_indicator: bool,
) -> dict[str, Any]:
    """Treina e avalia os modelos com ou sem as flags de valor ausente.

    As métricas dependentes de limiar usam a política de aceite (até 7% de
    inadimplência entre os aceitos), calculada no próprio conjunto avaliado.
    """
    results: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}
    curves: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    for name, estimator in build_estimators().items():
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(add_indicator=add_indicator)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        prob = pipeline.predict_proba(X_test)[:, 1]
        threshold = policy_threshold(y_test, prob)
        pred = (
            (prob > threshold).astype(int)
            if threshold is not None
            else pipeline.predict(X_test)
        )
        results[name] = {
            "threshold": threshold,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "average_precision": round(float(average_precision_score(y_test, prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, output_dict=True
            ),
        }

        fitted_models[name] = pipeline
        fpr, tpr, _ = roc_curve(y_test, prob)
        curves.append((name, fpr, tpr, float(results[name]["roc_auc"])))

    cv_summary: dict[str, Any] = {}
    cv_probabilities: dict[str, np.ndarray] = {}
    for name, estimator in build_estimators().items():
        out_of_fold = np.zeros(len(X_train), dtype=float)
        fold_scores: list[dict[str, float]] = []
        for train_idx, valid_idx in cv.split(X_train, y_train):
            pipeline = Pipeline(
                [
                    ("prep", build_preprocessor(add_indicator=add_indicator)),
                    ("model", clone(estimator)),
                ]
            )
            pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            prob = pipeline.predict_proba(X_train.iloc[valid_idx])[:, 1]
            threshold = policy_threshold(y_train.iloc[valid_idx], prob)
            pred = (
                (prob > threshold).astype(int)
                if threshold is not None
                else pipeline.predict(X_train.iloc[valid_idx])
            )
            out_of_fold[valid_idx] = prob
            fold_scores.append(
                {
                    "threshold": threshold,
                    "roc_auc": float(roc_auc_score(y_train.iloc[valid_idx], prob)),
                    "average_precision": float(
                        average_precision_score(y_train.iloc[valid_idx], prob)
                    ),
                    "f1": float(f1_score(y_train.iloc[valid_idx], pred)),
                    "recall": float(recall_score(y_train.iloc[valid_idx], pred)),
                    "precision": float(precision_score(y_train.iloc[valid_idx], pred)),
                }
            )
        cv_summary[name] = {
            metric: {
                "mean": round(
                    float(np.mean([fold[metric] for fold in fold_scores])), 4
                ),
                "std": round(float(np.std([fold[metric] for fold in fold_scores])), 4),
            }
            for metric in EVALUATION_METRICS
        }
        valid_thresholds = [
            fold["threshold"] for fold in fold_scores if fold["threshold"] is not None
        ]
        cv_summary[name]["threshold"] = {
            "mean": (
                round(float(np.mean(valid_thresholds)), 4)
                if valid_thresholds
                else None
            ),
            "std": (
                round(float(np.std(valid_thresholds)), 4)
                if valid_thresholds
                else None
            ),
        }
        cv_probabilities[name] = out_of_fold

    return {
        "results": results,
        "fitted": fitted_models,
        "curves": curves,
        "cv": cv_summary,
        "cv_probabilities": cv_probabilities,
        "test_probabilities": {
            name: fitted_models[name].predict_proba(X_test)[:, 1]
            for name in fitted_models
        },
    }


def _flag_columns(fitted_pipeline: Pipeline) -> list[str]:
    imputer = (
        fitted_pipeline.named_steps["prep"]
        .named_transformers_["num"]
        .named_steps["imp"]
    )
    indicator = getattr(imputer, "indicator_", None)
    if indicator is None:
        return []
    return [NUM_COLUMNS[int(index)] for index in indicator.features_]


def _logistic_flag_coefficients(fitted_pipeline: Pipeline) -> dict[str, float]:
    model = fitted_pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return {}
    feature_names = fitted_pipeline.named_steps["prep"].get_feature_names_out()
    coefficients = model.coef_[0]
    return {
        str(name).replace("num__missingindicator_", ""): round(float(coef), 5)
        for name, coef in zip(feature_names, coefficients)
        if "missingindicator" in str(name)
    }


def _null_flag_ablation(
    without_flags: dict[str, Any],
    with_flags: dict[str, Any],
) -> dict[str, Any]:
    """Compara as métricas dos modelos com e sem as flags de valor ausente."""
    best_pipeline = with_flags["fitted"][max(
        with_flags["results"],
        key=lambda item: with_flags["results"][item]["roc_auc"],
    )]
    models_payload: dict[str, Any] = {}
    for name in with_flags["results"]:
        test_metrics: dict[str, Any] = {}
        for metric in EVALUATION_METRICS:
            base = float(without_flags["results"][name][metric])
            flagged = float(with_flags["results"][name][metric])
            test_metrics[metric] = {
                "without_flags": base,
                "with_flags": flagged,
                "delta": round(flagged - base, 4),
            }
        cv_metrics: dict[str, Any] = {}
        for metric in EVALUATION_METRICS:
            base = float(without_flags["cv"][name][metric]["mean"])
            flagged = float(with_flags["cv"][name][metric]["mean"])
            cv_metrics[metric] = {
                "without_flags": base,
                "with_flags": flagged,
                "delta": round(flagged - base, 4),
            }
        models_payload[name] = {"test": test_metrics, "cv": cv_metrics}

    payload: dict[str, Any] = {
        "flag_columns": _flag_columns(best_pipeline),
        "models": models_payload,
    }
    coefficients: dict[str, float] = {}
    for pipeline in with_flags["fitted"].values():
        coefficients.update(_logistic_flag_coefficients(pipeline))
    if coefficients:
        payload["logistic_flag_coefficients"] = coefficients
    return payload


def _amounts_and_interest(
    df: pd.DataFrame,
    index: pd.Index,
    fill_value: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Valores emprestados e taxa de juros (em fração) para a curva de aceite."""
    amounts = df.loc[index, "valor do empréstimo"].to_numpy(dtype=float)
    interest = df.loc[index, "taxa de juros do empréstimo"].to_numpy(dtype=float)
    if np.isnan(interest).any():
        replacement = 0.0 if np.isnan(fill_value) else float(fill_value)
        interest = np.where(np.isnan(interest), replacement, interest)
    return amounts, interest / 100.0


def acceptance_curve(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    amounts: np.ndarray | None = None,
    interest_rates: np.ndarray | None = None,
    rates: tuple[float, ...] = ACCEPTANCE_RATES,
    lgd_scenarios: tuple[float, ...] = LGD_SCENARIOS,
) -> list[dict[str, Any]]:
    """Curva de aceite por taxa de aprovação.

    Aceita os pedidos de menor probabilidade de inadimplência até atingir a
    taxa pedida. O limiar é a maior probabilidade entre os aceitos; empates no
    limiar são incluídos, por isso a taxa realizada pode diferir da pedida.
    ``interest_rates`` deve vir em fração (ex.: 0,11 para 11%).
    """
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if len(y) != len(probs):
        raise ValueError("y_true e probabilities devem ter o mesmo tamanho")
    if len(y) == 0:
        raise ValueError("Base vazia para a curva de aceite")

    if amounts is not None:
        amounts = np.asarray(amounts, dtype=float)
    if interest_rates is not None:
        interest_rates = np.asarray(interest_rates, dtype=float)

    order = np.argsort(probs, kind="stable")
    positive_total = int(y.sum())
    curve: list[dict[str, Any]] = []
    for rate in rates:
        accepted_count = min(len(y), max(1, int(round(rate * len(y)))))
        threshold = float(probs[order[accepted_count - 1]])
        accepted_mask = probs <= threshold
        accepted = y[accepted_mask]
        rejected = y[~accepted_mask]
        bad_rate = float(accepted.mean()) if accepted.size else 0.0
        rejected_bad_recall = (
            float(rejected.sum() / positive_total) if positive_total else 0.0
        )
        row: dict[str, Any] = {
            "requested_acceptance_rate": float(rate),
            "realized_acceptance_rate": round(float(accepted_mask.mean()), 4),
            "threshold": round(threshold, 6),
            "accepted_count": int(accepted_mask.sum()),
            "bad_rate_accepted": round(bad_rate, 4),
            "rejected_bad_recall": round(rejected_bad_recall, 4),
        }
        if amounts is not None and interest_rates is not None:
            good = accepted_mask & (y == 0)
            bad = accepted_mask & (y == 1)
            gain = float((amounts[good] * interest_rates[good]).sum())
            loss = float(amounts[bad].sum())
            row["profit"] = {
                str(lgd): round(gain - float(lgd) * loss, 2)
                for lgd in lgd_scenarios
            }
        curve.append(row)
    return curve


def max_acceptance_for_target(
    curve: list[dict[str, Any]],
    max_bad_rate: float = ACCEPTANCE_TARGET["max_bad_rate"],
) -> dict[str, Any]:
    """Maior taxa de aceite que respeita a inadimplência máxima entre aceitos."""
    feasible = [
        row for row in curve if row["bad_rate_accepted"] <= float(max_bad_rate)
    ]
    if not feasible:
        return {
            "target_max_bad_rate": float(max_bad_rate),
            "met": False,
            "acceptance_rate": 0.0,
            "realized_acceptance_rate": 0.0,
            "threshold": None,
            "bad_rate_accepted": None,
            "rejected_bad_recall": None,
        }
    best = max(feasible, key=lambda row: row["realized_acceptance_rate"])
    return {
        "target_max_bad_rate": float(max_bad_rate),
        "met": True,
        "acceptance_rate": best["requested_acceptance_rate"],
        "realized_acceptance_rate": best["realized_acceptance_rate"],
        "threshold": best["threshold"],
        "bad_rate_accepted": best["bad_rate_accepted"],
        "rejected_bad_recall": best["rejected_bad_recall"],
    }


def policy_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    max_bad_rate: float = ACCEPTANCE_TARGET["max_bad_rate"],
    rates: tuple[float, ...] = ACCEPTANCE_RATES,
) -> float | None:
    """Limiar da política de aceite para a meta de inadimplência.

    Reaproveita a curva de aceite e devolve o limiar (já arredondado) do maior
    aceite que respeita ``max_bad_rate``. Retorna ``None`` quando nem a menor
    taxa da grade respeita a meta.
    """
    curve = acceptance_curve(y_true, probabilities, rates=rates)
    return max_acceptance_for_target(curve, max_bad_rate)["threshold"]


def _acceptance_for_index(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    df: pd.DataFrame,
    index: pd.Index,
    fill_value: float,
) -> dict[str, Any]:
    amounts, interest = _amounts_and_interest(df, index, fill_value)
    curve = acceptance_curve(y_true, probabilities, amounts, interest)
    return max_acceptance_for_target(curve)


def _build_acceptance_report(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    evaluation: dict[str, Any],
    cv: StratifiedKFold,
    best_name: str,
) -> dict[str, Any]:
    fill_value = float(
        df.loc[X_train.index, "taxa de juros do empréstimo"].median()
    )
    test_curve = acceptance_curve(
        y_test.to_numpy(),
        evaluation["test_probabilities"][best_name],
        *_amounts_and_interest(df, X_test.index, fill_value),
    )

    cv_report: dict[str, Any] = {}
    for name, probabilities in evaluation["cv_probabilities"].items():
        folds: list[dict[str, Any]] = []
        for fold_number, (_, valid_idx) in enumerate(
            cv.split(X_train, y_train), start=1
        ):
            row = _acceptance_for_index(
                y_train.iloc[valid_idx].to_numpy(),
                probabilities[valid_idx],
                df,
                X_train.index[valid_idx],
                fill_value,
            )
            row["fold"] = fold_number
            folds.append(row)
        realized = [
            row["realized_acceptance_rate"] for row in folds if row["met"]
        ]
        cv_report[name] = {
            "folds": folds,
            "mean_acceptance_rate": (
                round(float(np.mean(realized)), 4) if realized else 0.0
            ),
            "std_acceptance_rate": (
                round(float(np.std(realized)), 4) if realized else 0.0
            ),
            "target_met_all_folds": all(row["met"] for row in folds),
        }

    return {
        "target": ACCEPTANCE_TARGET,
        "lgd_scenarios": list(LGD_SCENARIOS),
        "test": {
            "model": best_name,
            "curve": test_curve,
            "max_acceptance": max_acceptance_for_target(test_curve),
        },
        "cv": cv_report,
    }


def train_and_evaluate_models(df: pd.DataFrame) -> dict[str, Any]:
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    evaluation = _evaluate_configuration(
        X_train, X_test, y_train, y_test, cv, add_indicator=True
    )
    without_flags = _evaluate_configuration(
        X_train, X_test, y_train, y_test, cv, add_indicator=False
    )
    results = evaluation["results"]
    fitted_models = evaluation["fitted"]
    curves = evaluation["curves"]
    cv_summary = evaluation["cv"]

    best_name = max(results, key=lambda item: results[item]["roc_auc"])
    best_model = fitted_models[best_name]
    permutation = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )

    importance = sorted(
        [
            {
                "feature": feature,
                "mean_decrease_auc": round(float(value), 5),
                "std": round(float(std), 5),
            }
            for feature, value, std in zip(
                X.columns, permutation.importances_mean, permutation.importances_std
            )
        ],
        key=lambda item: item["mean_decrease_auc"],
        reverse=True,
    )

    policy_cut = results[best_name]["threshold"]
    subgroup_diagnostics: dict[str, list[dict[str, Any]]] = {}
    for column in [
        "histórico de inadimplência no cadastro de crédito",
        "classificação do empréstimo",
        "tipo de propriedade da residência",
    ]:
        rows: list[dict[str, Any]] = []
        for level, group in df.loc[X_test.index].assign(_y=y_test).groupby(column):
            idx = group.index
            prob = best_model.predict_proba(X.loc[idx])[:, 1]
            pred = (
                (prob > policy_cut).astype(int)
                if policy_cut is not None
                else best_model.predict(X.loc[idx])
            )
            actual = y.loc[idx]
            rows.append(
                {
                    "group": str(level),
                    "n": int(len(idx)),
                    "positive_rate_actual": round(float(actual.mean()), 4),
                    "positive_rate_predicted": round(float(pred.mean()), 4),
                    "recall": round(
                        float(recall_score(actual, pred, zero_division=0)), 4
                    ),
                }
            )
        subgroup_diagnostics[column] = rows

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "model_results": results,
        "cv_summary": cv_summary,
        "best_model": best_name,
        "permutation_importance": importance,
        "subgroup_diagnostics": subgroup_diagnostics,
        "curves": curves,
        "null_flag_ablation": _null_flag_ablation(without_flags, evaluation),
        "acceptance": _build_acceptance_report(
            df, X_train, X_test, y_train, y_test, evaluation, cv, best_name
        ),
    }


def _value_boundaries(
    counts: np.ndarray,
    n_splits: int,
    min_train_fraction: float = 1 / 3,
) -> list[int]:
    """Fronteiras (índices exclusivos) entre valores únicos ordenados.

    A janela de treino cresce por valor: um mesmo valor de ``order_col`` nunca
    aparece simultaneamente no treino e no teste. A janela inicial garante ao
    menos ``min_train_fraction`` das linhas e dois valores únicos.
    """
    if n_splits < 1:
        raise ValueError("n_splits deve ser maior ou igual a 1")
    if len(counts) < n_splits + 2:
        raise ValueError(
            "Valores únicos insuficientes para a validação fora da distribuição"
        )

    cumulative = np.cumsum(counts)
    total = int(cumulative[-1])
    train_end = (
        int(np.searchsorted(cumulative, min_train_fraction * total, side="left")) + 1
    )
    train_end = min(max(train_end, 2), len(counts) - n_splits)

    boundaries = [train_end]
    for fold in range(n_splits - 1):
        start = boundaries[-1]
        previous_rows = int(cumulative[start - 1])
        remaining_rows = total - previous_rows
        target = remaining_rows / (n_splits - fold)
        max_end = len(counts) - (n_splits - fold - 1)
        best_end = start
        best_diff = float("inf")
        for end in range(start, max_end + 1):
            rows = int(cumulative[end - 1]) - previous_rows
            diff = abs(rows - target)
            if diff < best_diff:
                best_diff = diff
                best_end = end
        boundaries.append(best_end)

    boundaries.append(len(counts))
    return boundaries


def _holdout_boundary(counts: np.ndarray, train_fraction: float = 0.8) -> int:
    """Fronteira que deixa a fração de treino mais próxima de ``train_fraction``."""
    cumulative = np.cumsum(counts)
    target = train_fraction * int(cumulative[-1])
    candidates = range(1, len(counts))
    return min(candidates, key=lambda index: abs(int(cumulative[index - 1]) - target))


def _score_models(
    X: pd.DataFrame,
    y: pd.Series,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    estimators: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Treina cada modelo no corte e devolve métricas e probabilidades no teste.

    As métricas dependentes de limiar usam a política de aceite calculada no
    próprio conjunto de teste do corte.
    """
    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask], y.loc[test_mask]

    model_metrics: dict[str, Any] = {}
    model_probabilities: dict[str, np.ndarray] = {}
    for name, estimator in estimators.items():
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", clone(estimator)),
            ]
        )
        pipeline.fit(X_train, y_train)
        prob = pipeline.predict_proba(X_test)[:, 1]
        threshold = policy_threshold(y_test, prob)
        pred = (
            (prob > threshold).astype(int)
            if threshold is not None
            else pipeline.predict(X_test)
        )
        model_metrics[name] = {
            "threshold": threshold,
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "average_precision": round(
                float(average_precision_score(y_test, prob)), 4
            ),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "precision": round(
                float(precision_score(y_test, pred, zero_division=0)), 4
            ),
        }
        model_probabilities[name] = prob
    return model_metrics, model_probabilities


def distribution_shift_validation(
    df: pd.DataFrame,
    order_col: str = "Tempo de histórico de crédito",
    n_splits: int = 5,
    estimators: dict[str, Any] | None = None,
    min_train_fraction: float = 1 / 3,
    holdout_fraction: float = 0.8,
    policy_model: str | None = None,
) -> dict[str, Any]:
    """Validação fora da distribuição usando uma proxy temporal.

    O corte é feito por faixas do ``order_col``: a janela de treino cresce e o
    teste usa apenas valores de histórico estritamente maiores que os do treino.
    Como ``Tempo de histórico de crédito`` é correlacionado com a idade, o
    resultado mede a capacidade de extrapolar para outro perfil de cliente, e
    não a passagem do tempo.
    """
    if order_col not in df.columns:
        raise ValueError(f"Coluna de ordenação ausente: {order_col}")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    values, counts = np.unique(df[order_col].to_numpy(), return_counts=True)
    order = np.argsort(values)
    values, counts = values[order], counts[order]

    boundaries = _value_boundaries(counts, n_splits, min_train_fraction)
    model_factories = estimators if estimators is not None else build_estimators()
    fill_value = float(X["taxa de juros do empréstimo"].median())

    folds: list[dict[str, Any]] = []
    for fold_index in range(n_splits):
        train_values = values[: boundaries[fold_index]]
        test_values = values[boundaries[fold_index] : boundaries[fold_index + 1]]
        train_mask = df[order_col].isin(train_values).to_numpy()
        test_mask = df[order_col].isin(test_values).to_numpy()
        metrics, probabilities = _score_models(
            X, y, train_mask, test_mask, model_factories
        )
        fold_payload: dict[str, Any] = {
            "fold": fold_index + 1,
            "train_min": float(train_values.min()),
            "train_max": float(train_values.max()),
            "test_min": float(test_values.min()),
            "test_max": float(test_values.max()),
            "train_rows": int(train_mask.sum()),
            "test_rows": int(test_mask.sum()),
            "models": metrics,
        }
        if policy_model is not None:
            fold_payload["acceptance"] = _acceptance_for_index(
                y.loc[test_mask].to_numpy(),
                probabilities[policy_model],
                df,
                X.index[test_mask],
                fill_value,
            )
        folds.append(fold_payload)

    summary = {
        name: {
            metric: {
                "mean": round(
                    float(np.mean([fold["models"][name][metric] for fold in folds])), 4
                ),
                "std": round(
                    float(np.std([fold["models"][name][metric] for fold in folds])), 4
                ),
            }
            for metric in EVALUATION_METRICS
        }
        for name in model_factories
    }

    holdout_index = _holdout_boundary(counts, holdout_fraction)
    holdout_train_values = values[:holdout_index]
    holdout_test_values = values[holdout_index:]
    holdout_train_mask = df[order_col].isin(holdout_train_values).to_numpy()
    holdout_test_mask = df[order_col].isin(holdout_test_values).to_numpy()
    holdout_metrics, holdout_probabilities = _score_models(
        X, y, holdout_train_mask, holdout_test_mask, model_factories
    )
    holdout: dict[str, Any] = {
        "train_min": float(holdout_train_values.min()),
        "train_max": float(holdout_train_values.max()),
        "test_min": float(holdout_test_values.min()),
        "test_max": float(holdout_test_values.max()),
        "train_rows": int(holdout_train_mask.sum()),
        "test_rows": int(holdout_test_mask.sum()),
        "train_fraction": round(
            float(holdout_train_mask.mean()),
            4,
        ),
        "models": holdout_metrics,
    }
    if policy_model is not None:
        holdout["acceptance"] = _acceptance_for_index(
            y.loc[holdout_test_mask].to_numpy(),
            holdout_probabilities[policy_model],
            df,
            X.index[holdout_test_mask],
            fill_value,
        )

    payload: dict[str, Any] = {
        "order_column": order_col,
        "n_splits": n_splits,
        "strategy": "expanding_window_by_value",
        "min_train_fraction": min_train_fraction,
        "folds": folds,
        "summary": summary,
        "holdout": holdout,
    }
    if policy_model is not None:
        payload["acceptance"] = {
            "model": policy_model,
            "target": ACCEPTANCE_TARGET,
            "folds": [
                {**fold["acceptance"], "fold": fold["fold"]} for fold in folds
            ],
            "holdout": holdout["acceptance"],
            "target_met_all_folds": all(
                fold["acceptance"]["met"] for fold in folds
            ),
            "target_met_holdout": bool(holdout["acceptance"]["met"]),
        }
    return payload


def build_analysis_payload(
    df: pd.DataFrame | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    source_df = df if df is not None else load_credit_dataset(project_root)
    quality = summarize_quality(source_df)
    descriptive = summarize_descriptive(source_df)
    modeling = train_and_evaluate_models(source_df)
    oot = distribution_shift_validation(
        source_df, policy_model=modeling["best_model"]
    )
    oot["comparison"] = {
        name: {
            metric: {
                "stratified_kfold": modeling["cv_summary"][name][metric],
                "oot": oot["summary"][name][metric],
            }
            for metric in EVALUATION_METRICS
        }
        for name in modeling["cv_summary"]
    }
    acceptance = modeling["acceptance"]
    acceptance["oot"] = oot["acceptance"]

    payload = {
        "dataset": {
            "rows": int(source_df.shape[0]),
            "columns": int(source_df.shape[1]),
            "original_columns": list(source_df.columns),
            "column_names": list(source_df.columns),
            "dtypes": {
                column: str(dtype) for column, dtype in source_df.dtypes.items()
            },
        },
        "quality": quality,
        "descriptive_statistics": descriptive["summary"],
        "cardinality": descriptive["cardinality"],
        "class_distribution": descriptive["class_distribution"],
        "outliers_iqr": descriptive["outliers_iqr"],
        "target_rates_by_category": descriptive["target_rates_by_category"],
        "numeric_correlations_with_target": descriptive[
            "numeric_correlations_with_target"
        ],
        "models_test": modeling["model_results"],
        "models_cv": modeling["cv_summary"],
        "best_model": modeling["best_model"],
        "permutation_importance": modeling["permutation_importance"],
        "subgroup_diagnostics": modeling["subgroup_diagnostics"],
        "null_flag_ablation": modeling["null_flag_ablation"],
        "oot_validation": oot,
        "acceptance": acceptance,
        # Converte arrays NumPy das curvas ROC para listas, garantindo
        # serialização em JSON (evita TypeError: ndarray is not JSON serializable).
        "curves": [
            (name, fpr.tolist(), tpr.tolist(), float(auc))
            for name, fpr, tpr, auc in modeling["curves"]
        ],
        "split": {
            "test_size": 0.2,
            "random_state": 42,
            "train_rows": int(modeling["X_train"].shape[0]),
            "test_rows": int(modeling["X_test"].shape[0]),
        },
    }
    return payload


def save_analysis_payload(
    payload: dict[str, Any],
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    root = get_project_root(project_root)
    final_path = (
        Path(output_path)
        if output_path is not None
        else root / "artifacts" / "analysis_results.json"
    )
    final_path.parent.mkdir(parents=True, exist_ok=True)
    # Grava de forma atômica: escreve em um temporário e renomeia, evitando
    # arquivos JSON pela metade (corrompidos) se o processo falhar no meio.
    tmp_path = final_path.with_suffix(final_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    tmp_path.replace(final_path)
    return final_path


MODEL_FILENAME = "best_model.joblib"


def get_model_dir(project_root: str | Path | None = None) -> Path:
    root = get_project_root(project_root)
    return root / "models"


def save_model(
    pipeline: Any,
    project_root: str | Path | None = None,
    filename: str = MODEL_FILENAME,
) -> Path:
    model_dir = get_model_dir(project_root)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / filename
    joblib.dump(pipeline, path)
    return path


def load_model(
    project_root: str | Path | None = None, filename: str = MODEL_FILENAME
) -> Any:
    path = get_model_dir(project_root) / filename
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {path}")
    return joblib.load(path)


def ensure_id_column(df: pd.DataFrame) -> pd.DataFrame:
    """Garante uma coluna de identificador ``id`` baseada no índice do DataFrame.

    O CSV de entrada não possui coluna de ID, portanto uma é criada em memória
    (sem alterar o arquivo original) para permitir a seleção de registros.
    """
    df = df.copy()
    if "id" not in df.columns:
        df.insert(0, "id", range(len(df)))
    return df


def train_best_pipeline(df: pd.DataFrame) -> Any:
    """Treina o melhor pipeline (maior ROC-AUC) sobre o dataset completo.

    Retorna o Pipeline ajustado, pronto para inferência. O pré-processamento fica
    todo dentro do Pipeline/ColumnTransformer, evitando vazamento de dados.
    """
    modeling = train_and_evaluate_models(df)
    best_name = modeling["best_model"]

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    preprocessor = build_preprocessor(add_indicator=False)
    estimator = build_estimators()[best_name]

    pipeline = Pipeline([("prep", preprocessor), ("model", estimator)])
    pipeline.fit(X, y)
    return pipeline


def ensure_artifacts(
    project_root: str | Path | None = None,
) -> tuple[Path, Path]:
    """Garante a existência do payload JSON e do modelo joblib.

    Gera ``artifacts/analysis_results.json`` e ``models/best_model.joblib``
    automaticamente quando algum deles estiver ausente.
    """
    root = get_project_root(project_root)
    df = load_credit_dataset(project_root)
    df = ensure_id_column(df)

    json_path = root / "artifacts" / "analysis_results.json"
    model_path = get_model_dir(project_root) / MODEL_FILENAME

    if not json_path.exists():
        payload = build_analysis_payload(df, project_root)
        save_analysis_payload(payload, project_root, json_path)

    if not model_path.exists():
        pipeline = train_best_pipeline(df)
        save_model(pipeline, project_root, MODEL_FILENAME)

    return json_path, model_path
