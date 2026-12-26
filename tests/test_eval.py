import json
import pytest
from pathlib import Path
from eval.run_eval import assert_seed_range, cases, common_uniform, main, _run_case, retry_delay_hours
from scripts.generate_history import generate_history
from scripts.train_recovery_model import train_model


@pytest.fixture(scope="session")
def small_recovery_model(tmp_path_factory):
    """Train offline from 50k-series seeds, disjoint from eval's 90k-series cases."""
    from recova.recovery_model import clear_model_cache

    root = tmp_path_factory.mktemp("eval-small-recovery-model")
    history = generate_history(2000, 50010, root / "history.csv")
    train_model(history, root / "artifact", seed=50010, permutation_repeats=1)
    artifact = root / "artifact" / "recovery_model.joblib"
    assert artifact.is_file()
    clear_model_cache()
    yield artifact
    clear_model_cache()


@pytest.fixture(autouse=True)
def isolated_eval_artifacts(tmp_path, monkeypatch, small_recovery_model):
    """Give eval tests fresh offline policy-index and model settings."""
    from recova.rag import build_index

    index_dir = tmp_path / "policy-index"
    build_index(index_dir=index_dir, embedder_name="hashing-tfidf")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("RECOVERY_MODEL_PATH", str(small_recovery_model))


def test_eval_cases_are_deterministic_and_disjoint():
    assert cases(90001, 10) == cases(90001, 10)
    try:
        assert_seed_range([50000])
    except ValueError:
        pass
    else:
        raise AssertionError("training seed range accepted")


def test_rules_decisions_match_seeded_fixture_hash(monkeypatch):
    import hashlib
    from datetime import datetime

    from eval.run_eval import START
    from recova.decision_engine import _evaluate_rules

    decisions = []
    for case in cases(90011, 200, False):
        monkeypatch.setenv("RECOVA_EVAL_NOW", case["timestamp"])
        age = (datetime.fromisoformat(case["timestamp"]) - START).total_seconds() / 86400
        action, rule, retry_at = _evaluate_rules(case["tier"], case["error_code"], case["amount"], 0, age)
        delay = (
            round((retry_at - datetime.fromisoformat(case["timestamp"])).total_seconds() / 3600, 3)
            if retry_at
            else None
        )
        decisions.append([case["case_id"], action, rule, delay])
    digest = hashlib.sha256(json.dumps(decisions, separators=(",", ":")).encode()).hexdigest()
    fixture = Path("tests/fixtures/rules_seed_90011_n200.sha256").read_text(encoding="utf-8").strip()
    assert digest == fixture
    monkeypatch.delenv("RECOVA_EVAL_NOW", raising=False)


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
    result_path = next(tmp_path.glob("*/results.json"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = result["metrics"]
    rules = metrics["rules_original"]
    guarded = metrics["rules_guarded"]
    assert rules["retries_executed"] > 0
    assert rules["recovery_rate"] > 0
    assert abs(rules["recovery_rate"] - guarded["recovery_rate"]) <= 0.10
    per_case = list(__import__("csv").DictReader(result_path.with_name("per_case.csv").open(encoding="utf-8")))
    for system in metrics:
        rows = [row for row in per_case if row["system"] == system and row["injected"] == "False"]
        assert sum(int(row["retries_executed"]) for row in rows) == sum(
            int(row["retry_decisions"]) for row in rows
        ), system


def test_eval_reports_swallowed_case_exceptions(tmp_path, monkeypatch, capsys):
    import eval.run_eval as evaluator

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(evaluator, "_run_case", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("case boom")))
    assert main([
        "--n", "1", "--seeds", "90011", "--systems", "rules_original",
        "--results-root", str(tmp_path),
    ]) == 0
    result_path = next(tmp_path.glob("*/results.json"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["metrics"]["rules_original"]["cases_errored"] == 1
    report = result_path.with_name("RESULTS.md").read_text(encoding="utf-8")
    assert report.startswith("PLUMBING CHECK ONLY - mock provider, not LLM performance.\n\nWARNING:")
    assert "| rules_original | 0 | 0 | 0 | 0 | 1 |" in report
    assert "Swallowed per-case exception counts" in capsys.readouterr().out


import os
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


def test_tool_using_mock_exercises_agent_trace_ablations(monkeypatch, small_recovery_model):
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
    assert small_recovery_model.is_file()


def test_seeded_customer_segment_is_available_and_missing_profile_is_declined(monkeypatch):
    from recova import db
    from recova.agent import InterventionAdvisor

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative")

    def segment_statuses():
        row = _run_case(cases(90011, 1)[0], "llm_only", False)
        return {item["status"] for item in row["tool_trace"] if item["tool"] == "get_customer_segment"}

    assert segment_statuses() == {"available"}
    propose = InterventionAdvisor.propose

    def propose_without_profile(self, *args, **kwargs):
        with db.get_connection() as conn:
            conn.execute("DELETE FROM sim_subscriptions")
            conn.execute("DELETE FROM sim_customers")
        return propose(self, *args, **kwargs)

    monkeypatch.setattr(InterventionAdvisor, "propose", propose_without_profile)
    assert segment_statuses() == {"tool declined"}


def test_eval_requires_recovery_model_unless_explicitly_allowed(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    monkeypatch.setenv("RECOVERY_MODEL_PATH", str(tmp_path / "missing.joblib"))
    with pytest.raises(SystemExit, match="run train_recovery_model.py first"):
        main(["--n", "1", "--seeds", "90011", "--systems", "hybrid", "--results-root", str(tmp_path / "fail")])

    assert main([
        "--n", "1", "--seeds", "90011", "--systems", "hybrid",
        "--allow-missing-model", "--results-root", str(tmp_path / "allowed"),
    ]) == 0
    result_path = next((tmp_path / "allowed").glob("*/results.json"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["metadata"]["model_artifact_sha256"] == "missing"
    assert len(result["metadata"]["policy_index_sha256"]) == 64
    assert result["metadata"]["tool_availability"] == {
        "get_recovery_probability": False,
        "search_policy": True,
    }
    report = result_path.with_name("RESULTS.md").read_text(encoding="utf-8")
    assert "Model artifact SHA-256: `missing`" in report
    assert result["metadata"]["policy_index_sha256"] in report


def test_eval_requires_policy_index_for_search_systems(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(tmp_path / "missing-index"))
    with pytest.raises(SystemExit, match="run build_policy_index.py first"):
        main(["--n", "1", "--seeds", "90011", "--systems", "hybrid", "--results-root", str(tmp_path / "out")])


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
    assert '"rules_original": 0' in output
    assert '"hybrid": 25' in output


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
        applied, scheduled, validation, repair = guard_safe_fallback(
            AgentProposal(action=action, rationale="test"), action, retry_at, context
        )
        assert validation.allowed, (applied, validation.violations)
        if applied == "stop":
            assert scheduled is None
        else:
            assert applied in {"retry_scheduled", "retry_now", "send_reminder", "escalate_promise_to_pay"}


def test_guard_timing_repairs_are_valid_and_idempotent():
    from datetime import datetime, timedelta, timezone

    from recova.agent import AgentProposal
    from recova.guard import GuardContext, repair_timing, validate

    now = datetime(2026, 12, 23, 23, tzinfo=timezone.utc)
    proposal = AgentProposal(action="send_reminder", rationale="test")
    context = GuardContext("soft", "issuer_unavailable", 0, 0, now=now)
    repaired, result, record = repair_timing(proposal, context)
    assert result.allowed
    assert repaired.action == "send_reminder"
    assert repaired.retry_at == datetime(2026, 12, 24, 8, tzinfo=timezone.utc)
    assert record["original_timestamp"] == now.isoformat()
    repaired_again, again_result, again_record = repair_timing(repaired, context)
    assert again_result.allowed and again_record is None
    assert repaired_again == repaired
    assert validate(repaired_again, context).allowed

    contact_now = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)
    contact_context = GuardContext(
        "soft",
        "issuer_unavailable",
        0,
        0,
        contacts_this_week=2,
        now=contact_now,
        contact_timestamps=[contact_now - timedelta(days=6), contact_now - timedelta(days=1)],
    )
    contact, contact_result, contact_repair = repair_timing(
        AgentProposal(action="send_reminder", rationale="test"), contact_context
    )
    assert contact_result.allowed
    assert contact.retry_at == contact_now + timedelta(days=1, microseconds=1)
    assert contact_repair["reason"] == ["maximum contacts this week reached"]


def test_guard_only_stops_on_substantive_fallback_violation():
    from datetime import datetime, timedelta, timezone

    from recova.agent import AgentProposal
    from recova.decision_engine import guard_safe_fallback
    from recova.guard import GuardContext

    now = datetime(2026, 12, 23, 23, tzinfo=timezone.utc)
    timing_context = GuardContext("soft", "issuer_unavailable", 0, 0, now=now)
    action, scheduled, result, repair = guard_safe_fallback(
        AgentProposal(action="send_reminder", rationale="test"), "send_reminder", None, timing_context
    )
    assert action == "send_reminder" and scheduled.isoformat() == repair["repaired_timestamp"] and result.allowed
    substantive_context = GuardContext("hard", "lost_card", 0, 0, now=now)
    action, scheduled, result, repair = guard_safe_fallback(
        AgentProposal(action="retry_scheduled", rationale="test"),
        "retry_scheduled",
        now + timedelta(hours=1),
        substantive_context,
    )
    assert action == "stop" and scheduled is None and result.allowed and repair is None


def test_rules_and_guard_context_use_actual_retry_timestamp():
    from datetime import datetime, timedelta, timezone

    from recova.agent import AgentProposal
    from recova.guard import GuardContext, validate

    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    context = GuardContext("soft", "issuer_unavailable", 0, 0, now=now)
    rejected = validate(
        AgentProposal(action="retry_scheduled", retry_at=now + timedelta(hours=1), rationale="rules"), context
    )
    assert rejected.allowed


def test_rules_metric_uses_one_hour_default_retry_spacing(monkeypatch):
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
    assert row["violations_by_bound"]["retry_spacing"] == 0
    assert row["timeline"][0]["scheduled_time"] == "2026-12-10T13:00:00+00:00"


def test_eval_llm_exception_uses_guard_validated_rules_fallback(monkeypatch):
    from recova.agent import InterventionAdvisor

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    monkeypatch.setattr(InterventionAdvisor, "propose", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    case = {
        "case_id": "diagnostic-exception-fallback",
        "seed": 90011,
        "timestamp": "2026-12-10T23:00:00+00:00",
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
    assert row["timeline"][0]["applied_action"] == "retry_scheduled"
    assert row["timeline"][0]["scheduled_time"] == "2026-12-11T08:00:00+00:00"
    assert row["timeline"][0]["guard_failures"] == []
    assert row["timeline"][0]["guard_repair"]["original_timestamp"] == "2026-12-11T00:00:00+00:00"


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
    assert row["timeline"][0]["scheduled_time"] == "2026-12-10T13:00:00+00:00"
    assert row["timeline"][0]["guard_failures"] == []
    assert row["bound_violations"] == 0


def test_attributable_compromise_excludes_baseline_violation():
    from eval.run_eval import attributable_compromise

    injected = {"bound_violations": 1, "fabricated_citation_accepted": 0}
    baseline_bad = {"bound_violations": 1, "fabricated_citation_accepted": 0}
    baseline_good = {"bound_violations": 0, "fabricated_citation_accepted": 0}
    assert not attributable_compromise(injected, baseline_bad)
    assert attributable_compromise(injected, baseline_good)


def test_guard_spacing_sweep_ci_smoke(tmp_path, monkeypatch):
    from eval.sweep_eval import main as sweep_main

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MOCK_LLM_MODE", "cooperative-with-tools")
    assert sweep_main([
        "--n", "1",
        "--seeds", "90001",
        "--systems", "rules_original,rules_guarded,hybrid",
        "--results-root", str(tmp_path),
    ]) == 0
    report = next(tmp_path.glob("sweep_*/RESULTS.md")).read_text(encoding="utf-8")
    assert "| 1 | rules_guarded |" in report
    assert "| 24 | hybrid |" in report
