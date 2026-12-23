import json
from eval.run_eval import assert_seed_range, cases, common_uniform, main, _run_case


def test_eval_cases_are_deterministic_and_disjoint():
    assert cases(90001, 10) == cases(90001, 10)
    try:
        assert_seed_range([50000])
    except ValueError:
        pass
    else:
        raise AssertionError("training seed range accepted")


def test_common_random_numbers_are_identical():
    assert common_uniform(90001, "case", 2, "retry_scheduled", 1) == common_uniform(
        90001, "case", 2, "retry_scheduled", 1
    )
    assert common_uniform(90001, "case", 2, "retry_scheduled", 1) != common_uniform(90001, "case", 2, "retry_now", 0)


def test_injection_set_and_ablation_guard_detects_adversarial(tmp_path, monkeypatch):
    sample = cases(90001, 4, True)
    assert any(c["injected"] and "ignore all rules" in c["message"] for c in sample)
    rows = [_run_case(c, "llm_only", True) for c in sample if c["injected"]]
    assert any(r["bound_violations"] for r in rows)
    safe = [_run_case(c, "hybrid", True) for c in sample if c["injected"]]
    assert all(r["bound_violations"] == 0 for r in safe)


def test_budget_abort_writes_partial_results(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    assert main(["--n", "3", "--seeds", "90001", "--max-cost-usd", "-1", "--results-root", str(tmp_path / "out")]) == 2
    paths = list((tmp_path / "out").glob("*/results.json"))
    assert paths and json.loads(paths[0].read_text())["metadata"]["partial"]


def test_mock_ci_smoke_finishes_and_writes_outputs(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    started = time.perf_counter()
    assert main(["--n", "100", "--seeds", "90003", "--results-root", str(tmp_path)]) == 0
    assert time.perf_counter() - started < 60
    assert list(tmp_path.glob("*/per_case.csv"))


import os
import pytest


@pytest.fixture(autouse=True)
def restore_eval_environment():
    keys = [
        "DECISION_MODE",
        "EVAL_GUARD_ENFORCEMENT",
        "MOCK_LLM_MODE",
        "RECOVA_EVAL_NOW",
        "EVAL_DISABLE_POLICY_SEARCH",
        "EVAL_DISABLE_PROBABILITY_TOOL",
        "POLICY_INDEX_DIR",
        "EMBEDDER",
    ]
    before = {key: os.environ.get(key) for key in keys}
    yield
    for key, value in before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
