"""
api/console.py: JSON behind the web console in web/.

A "case" is one subscription's failed payment with every attempt made on it, so a payment
that was retried three times is counted once, not three times.
"""

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from recova import db
from recova.decision_engine import LOW_RISK_RETRY_THRESHOLD_PAISE, RETRY_BACKOFF_HOURS
from recova.messages import LIMITS, _fallback as template_message, validate_message
from recova.pipeline import process_failed_payment
from recova.policy_config import (
    MAX_CONTACTS_PER_WEEK,
    MAX_RETRIES,
    MIN_RETRY_SPACING_HOURS,
    QUIET_HOURS_END,
    QUIET_HOURS_START,
    STALE_DAYS,
)

ROOT = Path(__file__).parent.parent
router = APIRouter(prefix="/console", tags=["console"])

ERROR_CODES = Literal[
    "insufficient_funds", "issuer_unavailable", "GATEWAY_ERROR", "card_expired",
    "lost_card", "card_blacklisted", "do_not_honor",
]


def _utc(value) -> str | None:
    """Stored times mix "YYYY-MM-DD HH:MM:SS" and ISO 8601; both mean UTC."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat()


def _load(value, default):
    try:
        loaded = json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default
    return default if loaded is None else loaded


_ATTEMPTS = """
    SELECT p.id AS event_id, p.payment_id, p.subscription_id, p.customer_id, p.amount, p.error_code,
           p.error_description, p.created_at AS failed_at,
           c.classification, c.confidence, c.reason AS classification_reason, c.lookup_source,
           d.id AS decision_id, d.decision, d.rule_decision, d.llm_decision, d.decision_source,
           d.retry_at, d.rule_triggered, d.rule_explanation, d.guard_violations_json, d.guard_repair_json,
           d.citation_total, d.citation_valid,
           a.outcome, a.outcome_detail, a.executed_at
    FROM payment_events p
    LEFT JOIN classifications c ON c.payment_event_id = p.id
    LEFT JOIN decisions d ON d.classification_id = c.id
    LEFT JOIN actions_log a ON a.id = (SELECT MAX(id) FROM actions_log WHERE decision_id = d.id)
    WHERE p.status = 'failed' {where}
    ORDER BY p.id
"""


def _guard(row: dict) -> dict:
    """Say in one word what the guard did: allowed, moved, blocked, or not involved."""
    violations = _load(row["guard_violations_json"], [])
    repair = _load(row["guard_repair_json"], None)
    if any(str(v).startswith("LLM unavailable") for v in violations):
        verdict = "agent_unavailable"
    elif row["decision_source"] == "guard_override":
        verdict = "blocked"
    elif repair:
        verdict = "moved"
    elif row["llm_decision"]:
        verdict = "allowed"
    else:
        verdict = "rules_only"
    if repair:
        repair = {
            "from": _utc(repair.get("original_timestamp")),
            "to": _utc(repair.get("repaired_timestamp")),
            "reasons": repair.get("reason", []),
        }
    return {"verdict": verdict, "violations": violations, "repair": repair}


def _status(attempts: list[dict]) -> str:
    if any(a["outcome"] == "success" for a in attempts):
        return "recovered"
    last = attempts[-1]
    if last["decision"] == "stop":
        return "stopped"
    return "not_recovered" if last["outcome"] == "failure" else "open"


def _cases() -> list[dict]:
    with db.get_connection() as conn:
        rows = [dict(r) for r in conn.execute(_ATTEMPTS.format(where=""))]
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["subscription_id"], []).append(row)
    cases = []
    for subscription_id, attempts in grouped.items():
        last = attempts[-1]
        cases.append({
            "id": subscription_id,
            "payment_id": attempts[0]["payment_id"],
            "amount": attempts[0]["amount"] or 0,
            "error_code": last["error_code"],
            "failed_at": _utc(attempts[0]["failed_at"]),
            "attempts": len(attempts),
            "decision": last["decision"],
            "status": _status(attempts),
            "guard_changed": any(_guard(a)["verdict"] in ("moved", "blocked") for a in attempts),
        })
    cases.reverse()
    return cases


@router.get("/cases")
def list_cases(limit: int = Query(default=500, ge=1, le=5000)):
    """Totals over every case, plus the latest cases."""
    cases = _cases()
    totals = {s: {"cases": 0, "amount": 0} for s in ("recovered", "open", "not_recovered", "stopped")}
    for case in cases:
        totals[case["status"]]["cases"] += 1
        totals[case["status"]]["amount"] += case["amount"]
    return {
        "total_cases": len(cases),
        "total_amount": sum(c["amount"] for c in cases),
        "guard_changed": sum(c["guard_changed"] for c in cases),
        "by_status": totals,
        "cases": cases[:limit],
    }


@router.get("/case")
def get_case(id: str):
    """Every attempt on one subscription: what the rules, the agent and the guard each said."""
    with db.get_connection() as conn:
        rows = [dict(r) for r in conn.execute(_ATTEMPTS.format(where="AND p.subscription_id = ?"), (id,))]
        if not rows:
            raise HTTPException(status_code=404, detail="Case not found")
        attempts = []
        for row in rows:
            call = conn.execute(
                """SELECT provider, model, tokens_in, tokens_out, latency_ms, cost_usd, output_json FROM llm_calls
                   WHERE event_id = ? AND purpose = 'intervention_advisor' AND validated = 1
                   ORDER BY id DESC LIMIT 1""", (row["event_id"],)).fetchone()
            tools = conn.execute(
                "SELECT tool, args_json, result_json FROM agent_trace WHERE decision_id = ? ORDER BY step",
                (row["decision_id"],)).fetchall()
            agent = None
            if call:
                answer = _load(call["output_json"], {})
                agent = {
                    "action": row["llm_decision"],
                    "rationale": answer.get("rationale"),
                    "citations": answer.get("policy_citations") or [],
                    "citations_valid": row["citation_valid"], "citations_total": row["citation_total"],
                    **{k: call[k] for k in ("provider", "model", "tokens_in", "tokens_out", "latency_ms", "cost_usd")},
                }
            attempts.append({
                **{k: row[k] for k in (
                    "event_id", "error_code", "error_description", "classification", "confidence",
                    "classification_reason", "lookup_source", "decision", "rule_decision", "rule_triggered",
                    "rule_explanation", "decision_source", "outcome", "outcome_detail")},
                "failed_at": _utc(row["failed_at"]),
                "retry_at": _utc(row["retry_at"]),
                "executed_at": _utc(row["executed_at"]),
                "agent": agent,
                "guard": _guard(row),
                "tools": [{"tool": t["tool"], "args": _load(t["args_json"], {}),
                           "result": _load(t["result_json"], {})} for t in tools],
            })
    return {
        "id": id, "payment_id": rows[0]["payment_id"], "customer_id": rows[0]["customer_id"],
        "amount": rows[0]["amount"] or 0, "status": _status(rows), "attempts": attempts,
        "quiet_hours": [QUIET_HOURS_START, QUIET_HOURS_END],
    }


class TryPayment(BaseModel):
    amount_inr: int = Field(default=499, ge=1, le=100_000)
    error_code: ERROR_CODES = "insufficient_funds"
    age_days: int = Field(default=0, ge=0, le=25)
    prior_retries: int = Field(default=0, ge=0, le=5)


@router.post("/try")
def try_payment(body: TryPayment):
    """Create one simulated failed payment, run the real pipeline on it, and return its case id."""
    token = uuid.uuid4().hex[:10]
    subscription_id = f"sub_try_{token}"  # Fresh each time, so earlier runs do not add to the retry count.
    event = {
        "event_id": f"evt_try_{token}", "payment_id": f"pay_try_{token}", "subscription_id": subscription_id,
        "customer_id": "cust_try", "amount": body.amount_inr * 100, "currency": "INR", "status": "failed",
        "error_code": body.error_code, "error_description": f"Simulated {body.error_code}",
        "error_reason": body.error_code, "error_source": "bank", "error_step": "payment_authorization",
        "raw_payload": json.dumps({"simulated": True, "age_days": body.age_days}),
    }
    event_id = db.insert_payment_event(event)
    if body.age_days:
        failed_at = datetime.now(timezone.utc) - timedelta(days=body.age_days)
        with db.get_connection() as conn:
            conn.execute("UPDATE payment_events SET created_at = ? WHERE id = ?",
                         (failed_at.strftime("%Y-%m-%d %H:%M:%S"), event_id))
    if body.prior_retries:
        # Earlier retries hang off a separate attempt on the same subscription, not counted as a failed payment.
        prior = db.insert_payment_event({**event, "event_id": f"evt_try_{token}_prior", "status": "prior_attempt"})
        classification = db.insert_classification({
            "payment_event_id": prior, "error_code": body.error_code, "classification": "soft",
            "confidence": 1.0, "reason": "sandbox history", "lookup_source": "sandbox"})
        decision = db.insert_decision({
            "classification_id": classification, "decision": "retry_scheduled", "retry_at": None,
            "rule_triggered": "sandbox_history", "rule_explanation": "Earlier retry set up in the console"})
        for _ in range(body.prior_retries):
            db.insert_action_log({"decision_id": decision, "action_type": "retry_scheduled",
                                  "outcome": "failure", "outcome_detail": "earlier retry set up in the console"})
    result = process_failed_payment(event_id)
    if result.error:
        raise HTTPException(status_code=500, detail=result.error)
    return {"id": subscription_id, "event_id": event_id}


@router.get("/rules")
def rules():
    """The rules in the order they are checked, with the guard's limits."""
    used = {r["rule"]: r["trigger_count"] for r in db.get_rules_summary()}
    small = LOW_RISK_RETRY_THRESHOLD_PAISE // 100
    waits = ", ".join(str(h) for h in RETRY_BACKOFF_HOURS[:-1]) + f" and {RETRY_BACKOFF_HOURS[-1]}"
    table = [
        ("rule_1_stale_stop", f"The payment failed more than {STALE_DAYS} days ago", "stop",
         "Too old to keep contacting the customer."),
        ("rule_2_hard_permanent_stop", "The card is lost, stolen or blocked for good", "stop",
         "That card can never work again."),
        ("rule_3_hard_other_remind", "The customer has to fix something, such as an expired card", "send_reminder",
         "Another attempt can't work until they do."),
        ("rule_4_soft_max_retries_escalate", f"A temporary failure, already retried {MAX_RETRIES} times",
         "escalate_promise_to_pay", "Retries are used up, so a person takes over."),
        ("rule_5_soft_low_amount_retry_now", f"A temporary failure, never retried, ₹{small} or less", "retry_now",
         "A small first retry costs little."),
        ("rule_6_soft_retry_scheduled", "Any other temporary failure", "retry_scheduled",
         f"Waits {waits} hours before each retry in turn."),
    ]
    return {
        "rules": [{"name": n, "when": w, "action": a, "why": y, "used": used.get(n, 0)} for n, w, a, y in table],
        "limits": {
            "max_retries": MAX_RETRIES, "min_spacing_hours": MIN_RETRY_SPACING_HOURS, "stale_days": STALE_DAYS,
            "contacts_per_week": MAX_CONTACTS_PER_WEEK, "quiet_start": QUIET_HOURS_START, "quiet_end": QUIET_HOURS_END,
        },
        "mode": os.getenv("DECISION_MODE", "rules"),
    }


@router.get("/message")
def message(
    channel: Literal["email", "sms", "crm_ticket"] = "email",
    segment: Literal["standard", "high_value", "at_risk"] = "standard",
    name: str = Query(default="Asha", max_length=40),
):
    """The built-in template for one channel and customer segment, with the validator's verdict."""
    text = template_message(channel, name, segment)
    return {"text": text, "limit": LIMITS[channel], "problems": validate_message(channel, text)}


def _result_files() -> dict[str, Path]:
    folder = Path(os.getenv("EVAL_RESULTS_DIR", ROOT / "eval" / "results"))
    return {p.parent.name: p for p in sorted(folder.glob("*/results.json"), reverse=True)}


@router.get("/evaluations")
def evaluations():
    """Names of the saved evaluation runs, newest first."""
    return list(_result_files())


@router.get("/evaluations/{name}")
def evaluation(name: str):
    path = _result_files().get(name)  # Looked up by name, never joined into a path.
    if path is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("metadata", {})
    return {
        "name": name,
        "meta": {k: meta.get(k) for k in ("provider", "model", "seeds", "n_per_seed", "partial", "git_commit", "date")},
        "metrics": data.get("metrics", {}),
        "intervals": data.get("recovery_rate_ci95", {}),
        "paired": data.get("paired_vs_rules", {}),
    }
