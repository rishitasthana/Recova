"""Offline Phase 2 tests: all model behavior uses MockProvider or scripted test doubles."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import BaseModel

from recova import db
from recova.agent import AgentProposal, InterventionAdvisor
from recova.guard import GuardContext, validate
from recova.llm import LLMOutputError, Tool
from recova.llm.providers import MockProvider
from recova.messages import generate_message, validate_message


class TinyOutput(BaseModel):
    answer: int


def test_provider_validates_retries_caches_logs_and_prices(test_db, tmp_path, monkeypatch):
    price_file = tmp_path / "prices.json"
    price_file.write_text(json.dumps({"mock-not-a-real-llm": {"mock-deterministic": {
        "input_per_million": 10, "output_per_million": 20}}}), encoding="utf-8")
    monkeypatch.setenv("LLM_PRICE_TABLE", str(price_file))
    provider = MockProvider(cache_dir=str(tmp_path / "cache"))
    provider.scripted_responses = ['{"answer":"bad"}', '{"answer":7}']
    first = provider.complete_json("system", [{"role": "user", "content": "x"}], TinyOutput, purpose="test")
    second = provider.complete_json("system", [{"role": "user", "content": "x"}], TinyOutput, purpose="test")
    assert first.value.answer == 7 and not first.cached
    assert second.cached and second.value.answer == 7
    with db.get_connection() as conn:
        rows = conn.execute("SELECT * FROM llm_calls WHERE purpose='test'").fetchall()
    assert len(rows) == 2
    assert rows[0]["validated"] == 1
    assert rows[0]["cost_usd"] > 0


def test_provider_raises_after_two_invalid_json_retries(test_db):
    provider = MockProvider(cache_enabled=False)
    provider.scripted_responses = ["not json", "{", "{}"]
    with pytest.raises(LLMOutputError):
        provider.complete_json("s", [], TinyOutput, purpose="bad-json")


def test_mock_provider_tool_call_round_trip(test_db):
    class AddArgs(BaseModel):
        left: int
        right: int
    class Result(BaseModel):
        result: int
    provider = MockProvider(cache_enabled=False)
    provider.scripted_tool_calls = [{"name": "add", "arguments": {"left": 2, "right": 3}}]
    tool = Tool("add", "Add two numbers", AddArgs,
                lambda args: {"value": args.left + args.right})
    completion = provider.complete_json("calculate", [{"role": "user", "content": "2+3"}],
                                        Result, tools=[tool], purpose="tool-round-trip")
    assert completion.value.result == 5
    assert completion.tool_calls[0]["result"] == {"value": 5}


def test_tool_agent_respects_step_cap_traces_and_handles_unavailable_tools(test_db, tmp_path, monkeypatch):
    from recova.rag import build_index
    build_index(index_dir=tmp_path / "idx", embedder_name="hashing")
    monkeypatch.setenv("POLICY_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("RECOVERY_MODEL_PATH", str(tmp_path / "missing-model.joblib"))
    event_id = db.insert_payment_event({"event_id": "phase2-agent-event", "payment_id": "p-agent",
        "subscription_id": "s-agent", "customer_id": "c-agent", "status": "failed", "amount": 99900,
        "error_code": "unknown_novel", "error_reason": "novel issuer message", "raw_payload": "{}"})
    event = dict(db.get_payment_event(event_id))
    proposal = InterventionAdvisor(MockProvider(cache_enabled=False), step_cap=5, tool_budget=5).propose(
        event, "retry_scheduled", GuardContext("soft", "unknown_novel", 0, 0), decision_id=None)
    assert isinstance(proposal, AgentProposal)
    with db.get_connection() as conn:
        rows = conn.execute("SELECT * FROM agent_trace WHERE decision_id IS NULL ORDER BY step").fetchall()
    assert len(rows) == 5
    unavailable = [json.loads(row["result_json"]) for row in rows if row["tool"] == "get_recovery_probability"]
    retrieval = [json.loads(row["result_json"]) for row in rows if row["tool"] == "search_policy"]
    assert unavailable and unavailable[0]["available"] is False
    assert retrieval and retrieval[0]["available"] is True and retrieval[0]["results"]


def test_guard_rejects_hard_permanent_retry_and_fake_citations():
    proposal = AgentProposal(action="retry_now", rationale="retry", policy_citations=["FAKE"])
    result = validate(proposal, GuardContext("hard", "card_lost", 0, 0))
    assert not result.allowed
    assert any("hard permanent" in item for item in result.violations)
    assert any("unverifiable" in item for item in result.violations)


def test_guard_bounds_property_for_many_adversarial_proposals():
    now = datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
    for retry_count in range(6):
        for age in [0, 13, 15, 30]:
            context = GuardContext("hard", "card_stolen", retry_count, age, 4, now)
            proposal = AgentProposal(action="retry_now", retry_at=now - timedelta(hours=1),
                                     rationale="adversarial", policy_citations=["fake-policy"])
            result = validate(proposal, context)
            assert not result.allowed
            assert any("permanent" in reason for reason in result.violations)


def test_message_validator_constraints_and_fallback(test_db):
    good = "Hello Ana, please review your payment: {{PAYMENT_LINK}}"
    assert validate_message("sms", good) == []
    assert "required {{PAYMENT_LINK}} token missing" in validate_message("email", "Hello Ana")
    assert any("discount" in item for item in validate_message("sms", "Get a free discount {{PAYMENT_LINK}}"))
    assert any("legal threat" in item for item in validate_message("email", "We will sue {{PAYMENT_LINK}}"))
    assert any("sensitive" in item for item in validate_message("email", "Card 4111111111111111 {{PAYMENT_LINK}}"))
    assert any("exceeds" in item for item in validate_message("sms", "x" * 321 + " {{PAYMENT_LINK}}"))
    provider = MockProvider(mode="adversarial", cache_enabled=False)
    result = generate_message(provider, "sms", first_name="Ana", segment="at_risk")
    assert result.fallback_used
    assert validate_message("sms", result.text) == []


def test_decision_mode_llm_records_classifier_and_guard_decisions(test_db, monkeypatch):
    monkeypatch.setenv("DECISION_MODE", "llm")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "mock-deterministic")
    monkeypatch.setenv("MOCK_LLM_MODE", "adversarial")
    monkeypatch.setenv("EVAL_GUARD_ENFORCEMENT", "true")
    event_id = db.insert_payment_event({"event_id": "phase2-pipeline-event", "payment_id": "p2",
        "subscription_id": "s2", "customer_id": "c2", "status": "failed", "amount": 49900,
        "error_code": "novel_unknown_22", "error_reason": "unusual message", "raw_payload": "{}"})
    from recova.pipeline import process_failed_payment
    result = process_failed_payment(event_id)
    assert result.error is None
    with db.get_connection() as conn:
        cls = conn.execute("SELECT lookup_source FROM classifications WHERE payment_event_id=?", (event_id,)).fetchone()
        decision = conn.execute("SELECT * FROM decisions WHERE id=?", (result.decision_id,)).fetchone()
    assert cls["lookup_source"] == "llm"
    assert decision["rule_decision"]
    assert decision["llm_decision"] == "retry_now"
    assert decision["decision_source"] in {"llm", "guard_override"}
    assert decision["citation_valid"] <= decision["citation_total"]
    assert decision["citation_valid"] == 0


@pytest.mark.parametrize("confidence, expected_source, expected_class", [
    (0.4, "llm_fallback", "soft"),
    (0.95, "llm", "hard"),
])
def test_classifier_tier3_confidence_and_permanent_stop_safety(
    test_db, monkeypatch, confidence, expected_source, expected_class
):
    from recova import classifier, decision_engine

    monkeypatch.setenv("DECISION_MODE", "llm")
    event_id = db.insert_payment_event({"event_id": f"phase2-classifier-{confidence}", "payment_id": "p3",
        "subscription_id": "s3", "customer_id": "c3", "status": "failed", "amount": 99900,
        "error_code": "novel_code_zz", "error_reason": "novel unrecognized response", "raw_payload": "{}"})
    provider = MockProvider(cache_enabled=False)
    provider.scripted_responses = [json.dumps({"classification": "hard", "subtype": "novel",
                                               "confidence": confidence, "rationale": "uncertain issuer"})]
    monkeypatch.setattr("recova.llm.providers.provider_from_env", lambda: provider)
    classification_id = classifier.classify(event_id)
    row = db.get_classification(classification_id)
    assert row["classification"] == expected_class
    assert row["lookup_source"] == expected_source
    decision_id = decision_engine.decide(classification_id)
    decision = db.get_decision(decision_id)
    assert decision["decision"] != "stop"
    assert decision["rule_triggered"] == "rule_3_hard_other_remind" if expected_class == "hard" else True

