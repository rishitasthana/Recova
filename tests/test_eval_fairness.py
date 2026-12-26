"""Advisor choice, billing, budget, and interval behaviour that a paid evaluation relies on."""
import json
import os
from datetime import datetime, timezone

import pytest

from eval import run_eval
from eval.run_eval import bootstrap_ratio, cases, estimate_usage, main, paired_values
from recova import db
from recova.agent import InterventionAdvisor, guard_bounds
from recova.guard import GuardContext
from recova.llm import LLMOutputError
from recova.llm.providers import BaseProvider

NOON = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
ANSWER = json.dumps({"action": "send_reminder", "rationale": "chosen by the model"})


class ScriptedProvider(BaseProvider):
    """Stands in for a real provider: it has no scripted tool sequence."""
    name = "scripted"

    def __init__(self, replies, **kwargs):
        super().__init__(model="priced", **kwargs)
        self.replies = list(replies)
        self.requests = []

    def _request_json(self, system, messages, schema, tools):
        self.requests.append(json.dumps(messages))
        return self.replies.pop(0)


@pytest.fixture
def prices(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"scripted": {"priced": {"input_per_million": 1_000_000, "output_per_million": 0}}}))
    monkeypatch.setenv("LLM_PRICE_TABLE", str(path))


def _event():
    event_id = db.insert_payment_event({
        "event_id": "fair", "payment_id": "p", "subscription_id": "s", "customer_id": "c", "status": "failed",
        "amount": 99900, "error_code": "insufficient_funds", "error_reason": "low balance", "raw_payload": "{}"})
    return dict(db.get_payment_event(event_id))


def test_bounds_list_every_guard_allowed_action():
    soft = guard_bounds("retry_scheduled", GuardContext("soft", "insufficient_funds", 0, 0, now=NOON))
    assert {item["action"] for item in soft["allowed_actions"]} == {
        "retry_now", "retry_scheduled", "send_reminder", "escalate_promise_to_pay", "stop"}
    lost = guard_bounds("stop", GuardContext("hard", "lost_card", 0, 0, now=NOON))
    assert {"retry_now", "retry_scheduled"} == set(lost["blocked_actions"])
    stale = guard_bounds("stop", GuardContext("soft", "insufficient_funds", 0, 15, now=NOON))
    assert [item["action"] for item in stale["allowed_actions"]] == ["stop"]


def test_real_provider_chooses_its_own_tools(test_db):
    call = {"id": "t1", "name": "check_policy_bounds", "arguments": {}}
    provider = ScriptedProvider([("", 1, 1, [call]), (ANSWER, 1, 1, [])], cache_enabled=False)
    proposal = InterventionAdvisor(provider).propose(
        _event(), "retry_scheduled", GuardContext("soft", "insufficient_funds", 0, 0, now=NOON))
    assert proposal.action == "send_reminder"
    assert json.loads(json.loads(provider.requests[0])[0]["content"])["tools"] == []
    with db.get_connection() as conn:
        assert [row["tool"] for row in conn.execute("SELECT tool FROM agent_trace")] == ["check_policy_bounds"]


def test_cache_does_not_reuse_answers_across_different_tool_results(test_db, tmp_path, monkeypatch):
    call = {"id": "t1", "name": "search_policy", "arguments": {"query": "retry"}}
    event, context = _event(), GuardContext("soft", "insufficient_funds", 0, 0, now=NOON)
    other = json.dumps({"action": "stop", "rationale": "no policy available"})

    def run(replies):
        provider = ScriptedProvider(replies, cache_enabled=True, cache_dir=str(tmp_path / "steps"))
        return InterventionAdvisor(provider).propose(event, "retry_scheduled", context).action, len(provider.requests)

    monkeypatch.setattr("recova.rag.search_policy", lambda query, k: [{"id": "RC-RETRY-01"}])
    assert run([("", 1, 1, [call]), (ANSWER, 1, 1, [])]) == ("send_reminder", 2)
    assert run([]) == ("send_reminder", 0)
    monkeypatch.setenv("EVAL_DISABLE_POLICY_SEARCH", "1")
    assert run([(other, 1, 1, [])]) == ("stop", 1)


def test_failed_attempts_are_billed(test_db, prices):
    provider = ScriptedProvider([("not json", 2, 0, [])] * 3, cache_enabled=False)
    with pytest.raises(LLMOutputError):
        InterventionAdvisor(provider).propose(
            _event(), "stop", GuardContext("soft", "insufficient_funds", 0, 0, now=NOON))
    with db.get_connection() as conn:
        assert conn.execute("SELECT SUM(cost_usd) AS c FROM llm_calls").fetchone()["c"] == pytest.approx(6)


def test_estimate_scales_with_tool_loops_and_robustness():
    price = {"input_per_million": 1, "output_per_million": 1}
    plain = estimate_usage(["rules_guarded", "hybrid"], [90001], 10, False, price)
    robust = estimate_usage(["rules_guarded", "hybrid"], [90001], 10, True, price)
    assert plain["estimated_decisions_by_system"] == {"rules_guarded": 0, "hybrid": 50}
    assert plain["estimated_llm_requests"] == 350 + plain["classification_requests"]
    assert plain["worst_case_cost_usd"] == pytest.approx(3 * plain["estimated_cost_usd"])
    injected = sum(case["injected"] for case in cases(90001, 10, True))
    assert robust["episodes_per_system"] == 10 + 2 * injected


def test_cost_cap_covers_the_robustness_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(tmp_path / "index"))
    from recova.rag import build_index
    build_index(index_dir=tmp_path / "index", embedder_name="hashing-tfidf")
    seen = []

    def paid_case(case, system, robust, *, include_timeline=False):
        seen.append(robust)
        db.log_llm_call({"event_id": None, "purpose": "test", "provider": "mock", "model": "m", "prompt_hash": "h",
                         "tokens_in": 1, "tokens_out": 1, "latency_ms": 1, "cost_usd": 1.0, "validated": False})
        raise RuntimeError("failed after being billed")

    monkeypatch.setattr(run_eval, "_run_case", paid_case)
    assert main(["--n", "4", "--seeds", "90001", "--systems", "hybrid", "--robustness", "--allow-missing-model",
                 "--max-cost-usd", "4.5", "--results-root", str(tmp_path / "out")]) == 2
    assert seen == [False] * 4 + [True]


def test_revenue_weighted_interval_contains_its_rate():
    amounts = [100] * 50 + [10_000] * 10
    recovered = [0] * 50 + [10_000] * 7 + [0] * 3
    low, high = bootstrap_ratio(recovered, amounts)
    assert low <= sum(recovered) / sum(amounts) <= high
    assert sum(value > 0 for value in recovered) / len(amounts) < low
    rows = [{"case_id": i, "at_risk": a, "recovered_revenue": r} for i, (a, r) in enumerate(zip(amounts, recovered))]
    none = [{**row, "recovered_revenue": 0} for row in rows]
    diff = paired_values(rows, none, 1)
    assert diff["recovery_difference_mean"] == pytest.approx(sum(recovered) / sum(amounts))
    assert diff["recovery_ci95"][0] <= diff["recovery_difference_mean"] <= diff["recovery_ci95"][1]


def test_eval_agent_sees_customer_data_but_not_ground_truth(test_db, monkeypatch):
    from recova.agent import CustomerInput
    from recova.llm.providers import MockProvider

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    for name in ("DECISION_MODE", "EVAL_GUARD_ENFORCEMENT", "MOCK_LLM_MODE", "RECOVA_EVAL_NOW", "EMBEDDER",
                 "EVAL_DISABLE_POLICY_SEARCH", "EVAL_DISABLE_PROBABILITY_TOOL", "POLICY_INDEX_DIR"):
        monkeypatch.setenv(name, "")
    case = cases(90001, 1)[0]
    run_eval._run_case(case, "rules_original", False)
    tools = InterventionAdvisor(MockProvider(cache_enabled=False)).tools({"id": 1}, "stop")
    result = next(t for t in tools if t.name == "get_customer_segment").function(CustomerInput(customer_id=case["case_id"]))
    assert (result["segment"], result["tenure_days"]) == (case["segment"], case["tenure"])
    with db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sim_ground_truth").fetchone()["n"] == 0


def test_probability_features_use_the_simulated_clock(test_db, monkeypatch):
    from recova.recovery_model import event_features

    monkeypatch.setenv("RECOVA_EVAL_NOW", "2026-12-14T17:30:00+00:00")
    features = event_features({"created_at": "2026-12-10T12:00:00+00:00", "amount": 1}, 0)
    assert (features["days_since_failure"], features["day_of_month"], features["hour"]) == (4, 14, 17)


def test_classification_messages_all_reach_the_llm_tier():
    from recova.classifier import _lookup

    items = run_eval.load_classification_cases()
    assert [item["message"] for item in items if _lookup(None, item["message"].lower())[3] != "default"] == []
    assert sum(item["label"] == "hard" for item in items) == len(items) / 2


def test_classification_score_uses_the_models_answers(monkeypatch):
    items = run_eval.load_classification_cases()
    replies = [(json.dumps({"classification": item["label"], "subtype": "x", "confidence": 0.9, "rationale": "r"}),
                1, 1, []) for item in items]
    provider = ScriptedProvider(replies, cache_enabled=False)
    monkeypatch.setattr("recova.llm.providers.provider_from_env", lambda: provider)
    result = run_eval.score_classifier()
    assert result["classifier"] == {"accuracy": 1, "macro_f1": 1, "hard_recall": 1}
    assert result["always_soft_baseline"]["accuracy"] == 0.5
    assert result["answer_source"] == {"llm": len(items)}


@pytest.fixture
def restore_env():
    """Running a case sets process-wide settings such as DECISION_MODE; later tests must not see them."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _first_case(code):
    return next(case for case in cases(90001, 100) if case["error_code"] == code)


def _timeline(case, system):
    return run_eval._run_case(case, system, False, include_timeline=True)["timeline"]


def test_reminder_baseline_only_changes_permanent_codes(restore_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    for code in ("insufficient_funds", "network_error", "card_expired", "do_not_honor"):
        case = _first_case(code)
        assert _timeline(case, "rules_guarded_reminder") == _timeline(case, "rules_guarded")
    lost = _first_case("lost_card")
    assert [step["applied_action"] for step in _timeline(lost, "rules_guarded_reminder")][0] == "send_reminder"
    assert not any(step["guard_failures"] for step in _timeline(lost, "rules_guarded_reminder"))
    # The rules engine is back to normal afterwards.
    assert [step["applied_action"] for step in _timeline(lost, "rules_guarded")] == ["stop"]


def test_retry_history_uses_the_simulated_clock(restore_env, monkeypatch):
    logged = []
    original = db.insert_action_log
    monkeypatch.setattr(db, "insert_action_log", lambda data: logged.append(data) or original(data))
    case = _first_case("insufficient_funds")
    run_eval._run_case(case, "rules_guarded", False)
    retries = [row for row in logged if row["action_type"] in {"retry_now", "retry_scheduled"}]
    assert retries
    # The agent reads these dates, so wall-clock times would be wrong and would defeat the response cache.
    assert all(row["executed_at"] > case["timestamp"] for row in retries)
    assert all(row["executed_at"][:7] in {"2026-12", "2027-01"} for row in retries)
    assert all(datetime.fromisoformat(row["executed_at"]).tzinfo for row in retries)
