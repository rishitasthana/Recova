"""The web console: its page, and the JSON endpoints in api/console.py."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recova import db

WEB = Path(__file__).parent.parent / "web"


@pytest.fixture
def client(test_db, monkeypatch, tmp_path):
    monkeypatch.setenv("DECISION_MODE", "rules")
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path / "results"))
    from api.main import app
    with TestClient(app) as c:
        yield c


def _attempt(subscription, outcome, created_at, amount=49900, **decision):
    n = db.get_summary_metrics()["total_events"]
    event = db.insert_payment_event({
        "event_id": f"evt_{subscription}_{n}", "payment_id": f"pay_{subscription}", "subscription_id": subscription,
        "customer_id": "cust", "amount": amount, "currency": "INR", "status": "failed",
        "error_code": "insufficient_funds", "raw_payload": "{}"})
    with db.get_connection() as conn:
        conn.execute("UPDATE payment_events SET created_at = ? WHERE id = ?", (created_at, event))
    classification = db.insert_classification({
        "payment_event_id": event, "error_code": "insufficient_funds", "classification": "soft",
        "confidence": 1.0, "reason": "test", "lookup_source": "confirmed_table"})
    decision_id = db.insert_decision({
        "classification_id": classification, "decision": "retry_scheduled", "retry_at": None,
        "rule_triggered": "rule_6_soft_retry_scheduled", "rule_explanation": "test"})
    if decision:
        with db.get_connection() as conn:
            for column, value in decision.items():
                conn.execute(f"UPDATE decisions SET {column} = ? WHERE id = ?", (value, decision_id))
    db.insert_action_log({"decision_id": decision_id, "action_type": "retry_scheduled",
                          "outcome": outcome, "outcome_detail": None})
    return event


def test_page_and_its_files_are_served_without_outside_requests(client):
    page = client.get("/")
    assert page.status_code == 200 and "ReCova" in page.text
    for name in ("app.css", "app.js"):
        assert f"/static/{name}" in page.text
        assert client.get(f"/static/{name}").status_code == 200
    for file in WEB.iterdir():
        text = file.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in text and "https://" not in text, file.name


def test_mock_banner_is_kept():
    assert "PLUMBING CHECK ONLY" in (WEB / "app.js").read_text(encoding="utf-8")


def test_retries_of_one_payment_are_one_case(client):
    _attempt("sub_a", "failure", "2026-12-24 19:23:24")
    _attempt("sub_a", "success", "2026-12-25T22:23:13.254458+00:00")
    _attempt("sub_b", "failure", "2026-12-24 10:00:00", amount=10000)
    data = client.get("/console/cases").json()
    assert data["total_cases"] == 2 and data["total_amount"] == 59900
    assert data["by_status"]["recovered"] == {"cases": 1, "amount": 49900}
    assert data["by_status"]["not_recovered"] == {"cases": 1, "amount": 10000}
    case = client.get("/console/case", params={"id": "sub_a"}).json()
    assert [a["failed_at"] for a in case["attempts"]] == [
        "2026-12-24T19:23:24+00:00", "2026-12-25T22:23:13.254458+00:00"]
    assert client.get("/console/case", params={"id": "nope"}).status_code == 404


@pytest.mark.parametrize("columns, verdict", [
    ({}, "rules_only"),
    ({"llm_decision": "retry_scheduled", "decision_source": "hybrid"}, "allowed"),
    ({"decision_source": "guard_override", "guard_violations_json": '["maximum retry count reached"]'}, "blocked"),
    ({"decision_source": "guard_override", "guard_violations_json": '["LLM unavailable: x"]'}, "agent_unavailable"),
    ({"llm_decision": "retry_now", "decision_source": "hybrid", "guard_repair_json": json.dumps({
        "original_timestamp": "2026-12-22T06:50:52+00:00", "repaired_timestamp": "2026-12-22T08:00:00+00:00",
        "reason": ["action proposed during quiet hours"]})}, "moved"),
])
def test_guard_verdicts(client, columns, verdict):
    _attempt("sub_g", "failure", "2026-12-22 06:50:52", **columns)
    guard = client.get("/console/case", params={"id": "sub_g"}).json()["attempts"][0]["guard"]
    assert guard["verdict"] == verdict
    changed = client.get("/console/cases").json()["guard_changed"]
    assert changed == (1 if verdict in ("moved", "blocked") else 0)
    if verdict == "moved":
        assert guard["repair"]["to"] == "2026-12-22T08:00:00+00:00"


def test_try_counts_earlier_retries_for_that_payment_only(client):
    used_up = client.post("/console/try", json={"prior_retries": 3}).json()
    fresh = client.post("/console/try", json={"prior_retries": 0}).json()
    decide = lambda made: client.get("/console/case", params={"id": made["id"]}).json()["attempts"][-1]["decision"]  # noqa: E731
    assert decide(used_up) == "escalate_promise_to_pay"
    assert decide(fresh) == "retry_now"
    assert client.get("/console/cases").json()["total_cases"] == 2
    old = client.post("/console/try", json={"age_days": 20}).json()
    assert decide(old) == "stop"
    assert client.post("/console/try", json={"error_code": "made_up"}).status_code == 422


def test_rules_cover_every_rule_in_order(client):
    from recova.decision_engine import RULES
    data = client.get("/console/rules").json()
    assert [r["name"] for r in data["rules"]] == list(RULES)
    assert data["mode"] == "rules"


def test_message_template_passes_its_own_checks(client):
    for channel in ("email", "sms", "crm_ticket"):
        data = client.get("/console/message", params={"channel": channel, "name": "<b>Asha</b>"}).json()
        assert data["problems"] == [] and "{{PAYMENT_LINK}}" in data["text"]


def test_evaluations_are_listed_and_only_known_names_open(client, tmp_path):
    assert client.get("/console/evaluations").json() == []
    run = tmp_path / "results" / "run1"
    run.mkdir(parents=True)
    (run / "results.json").write_text(json.dumps({
        "metadata": {"provider": "mock", "partial": True}, "metrics": {"hybrid": {"recovery_rate": 0.5}}}), encoding="utf-8")
    assert client.get("/console/evaluations").json() == ["run1"]
    data = client.get("/console/evaluations/run1").json()
    assert data["meta"]["partial"] is True and data["metrics"]["hybrid"]["recovery_rate"] == 0.5
    assert client.get("/console/evaluations/..%2Frun1").status_code == 404
