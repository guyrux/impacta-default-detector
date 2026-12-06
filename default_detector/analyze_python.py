from __future__ import annotations

import json

from default_detector import plots
from default_detector.analysis import (
    build_analysis_payload,
    get_project_root,
    load_credit_dataset,
    save_analysis_payload,
    save_model,
    train_best_pipeline,
)


def main() -> None:
    """Executa a análise completa, grava artefatos, figuras e o modelo."""
    root = get_project_root()
    fig_dir = root / "figures"
    art_dir = root / "artifacts"
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    df = load_credit_dataset(root)
    payload = build_analysis_payload(df, root)

    plots.plot_target_distribution(df, output_dir=fig_dir)
    plots.plot_numeric_by_target(df, output_dir=fig_dir)
    plots.plot_numeric_correlation(df, output_dir=fig_dir)
    plots.plot_categorical_rates(df, output_dir=fig_dir)
    plots.plot_roc_curves(payload["curves"], output_dir=fig_dir)
    plots.plot_permutation_importance(
        payload["permutation_importance"],
        payload["best_model"],
        output_dir=fig_dir,
    )
    plots.plot_oot_auc(payload["oot_validation"], output_dir=fig_dir)
    plots.plot_acceptance_curve(payload["acceptance"], output_dir=fig_dir)

    save_analysis_payload(payload, root)
    save_model(train_best_pipeline(df), root)

    df.to_csv(
        root / "data" / "interim" / "cleaned_credit_risk_dataset.csv",
        sep=";",
        index=False,
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "duplicates": payload["quality"]["duplicates"],
                "missing_total": int(df.isna().sum().sum()),
                "class_dist": payload["class_distribution"],
                "best_model": payload["best_model"],
                "acceptance_max": payload["acceptance"]["test"]["max_acceptance"],
                "results": payload["models_test"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
