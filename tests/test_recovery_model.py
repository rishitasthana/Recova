"""Phase 4 tests for observed outcomes, split safety, calibration and tool availability."""
import json

import pandas as pd

from recova.model_features import FEATURE_COLUMNS, FORBIDDEN_FEATURE_TOKENS, TARGET_COLUMN, TIMESTAMP_COLUMN
from recova.recovery_model import clear_model_cache, predict_recovery
from scripts.generate_history import generate_history
from scripts.train_recovery_model import time_split, train_model


def test_feature_contract_has_no_ground_truth_or_simulator_internals():
    forbidden = [column for column in FEATURE_COLUMNS
                 if any(token in column.lower() for token in FORBIDDEN_FEATURE_TOKENS)]
    assert forbidden == []
    assert TARGET_COLUMN == "recovered"
    assert TIMESTAMP_COLUMN not in FEATURE_COLUMNS


def test_history_seed_is_deterministic_and_contains_observed_outcomes_only(tmp_path):
    first = generate_history(500, 50001, tmp_path / "one.csv")
    second = generate_history(500, 50001, tmp_path / "two.csv")
    assert first.read_bytes() == second.read_bytes()
    columns = set(pd.read_csv(first, nrows=1).columns)
    assert columns == {*FEATURE_COLUMNS, TIMESTAMP_COLUMN, TARGET_COLUMN}
    assert not any("probability" in col or "ground_truth" in col or "simulator" in col for col in columns)


def test_time_split_has_strictly_disjoint_timestamps(tmp_path):
    path = generate_history(800, 50002, tmp_path / "history.csv")
    train, calibration, validation = time_split(pd.read_csv(path))
    assert train[TIMESTAMP_COLUMN].max() < calibration[TIMESTAMP_COLUMN].min()
    assert calibration[TIMESTAMP_COLUMN].max() < validation[TIMESTAMP_COLUMN].min()


def test_same_seed_produces_identical_metrics_and_loadable_artifact(test_db, tmp_path, monkeypatch):
    history = generate_history(1000, 50003, tmp_path / "history.csv")
    metrics_a = train_model(history, tmp_path / "a", seed=50003, permutation_repeats=1)
    metrics_b = train_model(history, tmp_path / "b", seed=50003, permutation_repeats=1)
    assert metrics_a == metrics_b
    assert (tmp_path / "a" / "recovery_model.joblib").is_file()
    assert (tmp_path / "a" / "calibration_curve.png").is_file()
    stored = json.loads((tmp_path / "a" / "recovery_metrics.json").read_text(encoding="utf-8"))
    assert stored == metrics_a
    row = pd.read_csv(history, nrows=1).iloc[0]
    features = {name: row[name] for name in FEATURE_COLUMNS}
    prediction = predict_recovery(features, tmp_path / "a" / "recovery_model.joblib")
    assert prediction["available"] is True
    assert 0 <= prediction["probability"] <= 1
    assert prediction["top_factors"]
    monkeypatch.setenv("RECOVERY_MODEL_PATH", str(tmp_path / "a" / "recovery_model.joblib"))
    from recova import db
    from recova.agent import EmptyInput, InterventionAdvisor
    from recova.llm.providers import MockProvider
    event_id = db.insert_payment_event({"event_id": "phase4-model-tool", "payment_id": "p-model",
        "subscription_id": "s-model", "customer_id": "c-model", "status": "failed", "amount": 49900,
        "error_code": "issuer_unavailable", "error_reason": "issuer unavailable", "raw_payload": "{}"})
    event = dict(db.get_payment_event(event_id))
    tool = next(item for item in InterventionAdvisor(MockProvider(cache_enabled=False)).tools(event, "retry_scheduled")
                if item.name == "get_recovery_probability")
    tool_result = tool.function(EmptyInput())
    assert tool_result["available"] is True
    assert 0 <= tool_result["probability"] <= 1
    assert tool_result["top_factors"]


def test_missing_model_tool_returns_unavailable_without_raising(tmp_path, caplog):
    clear_model_cache()
    result = predict_recovery({}, tmp_path / "absent.joblib")
    second = predict_recovery({}, tmp_path / "absent.joblib")
    assert result["available"] is False
    assert second["available"] is False
    assert "not trained" in result["reason"]
    assert "artifact missing" in caplog.text
    assert sum("artifact missing" in record.message for record in caplog.records) == 1
