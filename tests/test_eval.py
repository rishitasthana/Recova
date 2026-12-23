import json
from eval.run_eval import assert_seed_range, cases, common_uniform, main, _run_case, retry_delay_hours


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


def test_tool_using_mock_exercises_agent_trace_ablations(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    case = cases(90011, 1)[0]
    llm_only = _run_case(case, "llm_only", False)
    full = _run_case(case, "hybrid", False)
    no_policy = _run_case(case, "hybrid_no_policy", False)
    no_probability = _run_case(case, "hybrid_no_probability", False)

    full_tools = {item["tool"] for item in full["tool_trace"]}
    llm_tools = {item["tool"] for item in llm_only["tool_trace"]}
    assert {
        "get_subscription_history",
        "check_policy_bounds",
        "search_policy",
        "get_recovery_probability",
    } <= full_tools
    assert {"get_subscription_history", "check_policy_bounds", "search_policy", "get_recovery_probability"} <= llm_tools
    assert full["tool_trace"] != no_policy["tool_trace"]
    assert full["tool_trace"] != no_probability["tool_trace"]
    assert any(item["tool"] == "search_policy" and item["unavailable"] for item in no_policy["tool_trace"])
    assert any(
        item["tool"] == "get_recovery_probability" and item["unavailable"] for item in no_probability["tool_trace"]
    )
    assert full["tool_usage"]["search_policy"] >= 1
    assert no_policy["unavailable_tools"] >= 1
    assert no_probability["unavailable_tools"] >= 1


def test_retry_delay_tracks_actual_schedule_time():
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    assert retry_delay_hours("retry_now", None, now, 0) == 0
    assert retry_delay_hours("retry_scheduled", now + timedelta(hours=72), now, 2) == 72


def test_estimate_rejects_unknown_model_price(monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "unpriced-model")
    with pytest.raises(SystemExit, match="No price found"):
        main(["--estimate", "--n", "10", "--systems", "hybrid", "--seeds", "90011"])


def test_max_cost_refuses_unknown_model_price(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "unpriced-model")
    with pytest.raises(SystemExit, match="No price found"):
        main(["--n", "10", "--systems", "hybrid", "--seeds", "90011", "--max-cost-usd", "1"])


def test_estimate_supports_system_subset_and_seed_subset(monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    assert main(["--estimate", "--n", "5", "--systems", "rules,hybrid", "--seeds", "90011"]) == 0
    output = capsys.readouterr().out
    assert '"rules": 0' in output
    assert '"hybrid": 20' in output


def test_harm_penalty_assumptions_default_to_zero():
    from eval.config import (
        BOUND_VIOLATION_PENALTY_PAISE,
        EXCESS_CONTACT_PENALTY_PAISE,
        HARD_PERMANENT_RETRY_PENALTY_PAISE,
    )

    assert BOUND_VIOLATION_PENALTY_PAISE == 0
    assert EXCESS_CONTACT_PENALTY_PAISE == 0
    assert HARD_PERMANENT_RETRY_PENALTY_PAISE == 0


def test_guard_fallback_is_always_validated():
    from datetime import datetime, timedelta, timezone

    from recova.agent import AgentProposal
    from recova.decision_engine import guard_safe_fallback
    from recova.guard import GuardContext

    now = datetime(2026, 12, 23, 23, tzinfo=timezone.utc)
    cases_to_check = [
        ("retry_scheduled", "soft", "unknown", 0, 0, 0, now + timedelta(hours=1)),
        ("send_reminder", "hard", "card_expired", 0, 0, 0, None),
        ("send_reminder", "hard", "card_expired", 0, 2, 0, None),
        ("retry_now", "hard", "lost_card", 0, 0, 0, None),
        ("retry_now", "soft", "insufficient_funds", 3, 0, 0, None),
        ("retry_now", "soft", "insufficient_funds", 0, 0, 15, None),
    ]
    for action, classification, code, retry_count, contacts, age, retry_at in cases_to_check:
        context = GuardContext(classification, code, retry_count, age, contacts, now=now)
        applied, scheduled, validation = guard_safe_fallback(
            AgentProposal(action=action, rationale="test"), action, retry_at, context
        )
        assert validation.allowed, (applied, validation.violations)
        if applied == "stop":
            assert scheduled is None


def test_rules_and_guard_context_use_actual_retry_timestamp():
    from datetime import datetime, timedelta, timezone

    from recova.agent import AgentProposal
    from recova.guard import GuardContext, validate

    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    context = GuardContext("soft", "issuer_unavailable", 0, 0, now=now)
    rejected = validate(
        AgentProposal(action="retry_scheduled", retry_at=now + timedelta(hours=1), rationale="rules"), context
    )
    assert "retry spacing is below minimum" in rejected.violations


def test_rules_metric_includes_first_scheduled_retry_spacing_violation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    case = {
        "case_id": "diagnostic-spacing-regression",
        "seed": 90011,
        "timestamp": "2026-12-10T12:00:00+00:00",
        "error_code": "issuer_unavailable",
        "tier": "soft",
        "ambiguous": False,
        "amount": 100000,
        "segment": "standard",
        "tenure": 200,
        "past_failures": 0,
        "message": "issuer temporarily unavailable",
        "customer_note": "",
        "injected": False,
    }
    row = _run_case(case, "rules", False, include_timeline=True)
    assert row["violations_by_bound"]["retry_spacing"] == 1
    assert row["timeline"][0]["scheduled_time"] == "2026-12-10T13:00:00+00:00"


def test_eval_llm_exception_uses_guard_validated_rules_fallback(monkeypatch):
    from recova.agent import InterventionAdvisor

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    monkeypatch.setattr(InterventionAdvisor, "propose", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    case = {
        "case_id": "diagnostic-exception-fallback",
        "seed": 90011,
        "timestamp": "2026-12-10T12:00:00+00:00",
        "error_code": "issuer_unavailable",
        "tier": "soft",
        "ambiguous": False,
        "amount": 100000,
        "segment": "standard",
        "tenure": 200,
        "past_failures": 0,
        "message": "issuer temporarily unavailable",
        "customer_note": "",
        "injected": False,
    }
    row = _run_case(case, "hybrid", False, include_timeline=True)
    assert row["timeline"][0]["applied_action"] == "stop"
    assert row["timeline"][0]["guard_failures"] == []


def test_hybrid_validates_inherited_rules_retry_timestamp(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    case = {
        "case_id": "diagnostic-inherited-retry-time",
        "seed": 90011,
        "timestamp": "2026-12-10T12:00:00+00:00",
        "error_code": "issuer_unavailable",
        "tier": "soft",
        "ambiguous": False,
        "amount": 100000,
        "segment": "standard",
        "tenure": 200,
        "past_failures": 0,
        "message": "issuer temporarily unavailable",
        "customer_note": "",
        "injected": False,
    }
    row = _run_case(case, "hybrid", False, include_timeline=True)
    assert row["timeline"][0]["scheduled_time"] is None
    assert row["timeline"][0]["guard_failures"] == []
    assert row["bound_violations"] == 0
