import importlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")


def test_predict_record_with_fake_pipeline():
    from default_detector.app.inference_logic import predict_record

    class FakePipeline:
        def __init__(self) -> None:
            self.last_features = None

        def predict(self, features):
            self.last_features = features
            return [1]

        def predict_proba(self, features):
            return np.array([[0.25, 0.75]])

    pipeline = FakePipeline()
    record = pd.DataFrame({"id": [7], "a": [1.0], "b": ["x"]})

    prediction, probability = predict_record(pipeline, record)

    assert prediction == 1
    assert probability == pytest.approx(0.75)
    assert isinstance(prediction, int)
    assert isinstance(probability, float)
    assert pipeline.last_features is not None
    assert "id" not in pipeline.last_features.columns
    assert list(pipeline.last_features.columns) == ["a", "b"]

    # Também funciona quando o registro não possui coluna "id".
    record_no_id = pd.DataFrame({"a": [2.0], "b": ["y"]})
    prediction2, probability2 = predict_record(pipeline, record_no_id)
    assert prediction2 == 1
    assert probability2 == pytest.approx(0.75)


def test_load_data_with_id(tmp_path: Path):
    from default_detector.app.inference_logic import load_data_with_id

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    original = pd.DataFrame({"idade": [30, 40], "renda": [1000, 2000]})
    original.to_csv(
        raw_dir / "credit_risk_dataset.csv",
        sep=";",
        index=False,
        encoding="utf-8-sig",
    )

    result = load_data_with_id(tmp_path)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns)[0] == "id"
    assert result["id"].tolist() == [0, 1]
    assert list(result.columns[1:]) == list(original.columns)
    pd.testing.assert_frame_equal(
        result.drop(columns=["id"]).reset_index(drop=True),
        original.reset_index(drop=True),
    )


APP_MODULES = [
    "default_detector.app",
    "default_detector.app.common",
    "default_detector.app.results",
    "default_detector.app.results_data",
    "default_detector.app.inference",
    "default_detector.app.inference_logic",
]


@pytest.mark.parametrize("module_name", APP_MODULES)
def test_app_modules_import_without_side_effects(module_name, monkeypatch):
    # Força reexecução do módulo, para que efeitos de importação sejam observáveis.
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            del sys.modules[name]

    import streamlit as st

    def _raise(*args, **kwargs):
        raise RuntimeError("efeito colateral durante importação")

    monkeypatch.setattr(st, "markdown", _raise, raising=False)
    monkeypatch.setattr(st, "spinner", _raise, raising=False)
    monkeypatch.setattr(st, "set_page_config", _raise, raising=False)
    monkeypatch.setattr(st, "caption", _raise, raising=False)

    import pandas as pd

    monkeypatch.setattr(pd, "read_csv", _raise, raising=False)

    try:
        import joblib

        monkeypatch.setattr(joblib, "load", _raise, raising=False)
        monkeypatch.setattr(joblib, "dump", _raise, raising=False)
    except ImportError:
        pass

    module = importlib.import_module(module_name)

    # Constantes de página não devem existir como globais nos módulos do pacote.
    for forbidden in ("ROOT", "JSON_PATH", "MODEL_PATH"):
        assert forbidden not in module.__dict__, (
            f"{module_name} não deve definir {forbidden}"
        )

    # inference_logic é lógica pura: não deve depender de Streamlit.
    if module_name == "default_detector.app.inference_logic":
        assert "st" not in module.__dict__


import ast


def test_inference_logic_does_not_import_streamlit():
    import default_detector.app.inference_logic as logic

    source_path = Path(logic.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_modules.add(node.module.split(".")[0])
    assert "streamlit" not in imported_modules
    assert "st" not in logic.__dict__


def test_regenerate_payload_writes_json(tmp_path: Path, monkeypatch):
    import default_detector.app.results_data as rd

    fake_payload = {"ok": True}

    class FakeSpinner:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(rd.st, "spinner", lambda *a, **k: FakeSpinner())
    monkeypatch.setattr(rd, "load_credit_dataset", lambda root: "df")
    monkeypatch.setattr(rd, "build_analysis_payload", lambda df, root: fake_payload)
    saved = {}

    def fake_save(payload, root, json_path):
        saved["payload"] = payload
        saved["root"] = root
        saved["path"] = json_path
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload), encoding="utf-8")
        return json_path

    monkeypatch.setattr(rd, "save_analysis_payload", fake_save)

    json_path = tmp_path / "artifacts" / "analysis_results.json"
    result = rd.regenerate_payload(tmp_path, json_path)

    assert saved["payload"] == fake_payload
    assert saved["path"] == json_path
    assert result == fake_payload
    assert json_path.exists()