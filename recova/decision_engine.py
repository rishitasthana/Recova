"""
recova/decision_engine.py — Decision engine with fully explicit, traceable rules.

Rules are evaluated TOP-TO-BOTTOM. First match wins.
This precedence order is deliberate and documented:
  Rule 1 is checked first so that stale events never trigger a retry or
  reminder regardless of decline type — policy takes priority over recovery.

Every branch writes rule_triggered (short name) + rule_explanation
(full sentence) to the decisions table so any row is traceable to one rule.

retry_count is derived from db.get_retry_count() — the audit log is the
single source of truth; there is no separate mutable counter.
"""

import logging
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from recova import db
from recova.policy_config import HARD_PERMANENT_CODES, MAX_RETRIES as POLICY_MAX_RETRIES, STALE_DAYS

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Top-of-file constants — change these to tune behaviour without touching logic
# ─────────────────────────────────────────────────────────────────────────────

MAX_RETRIES: int = POLICY_MAX_RETRIES
"""Maximum retry attempts per subscription before escalating."""

NO_CONTACT_AFTER_DAYS: int = STALE_DAYS
"""Abandon recovery if the original payment failure is older than this."""

RETRY_BACKOFF_HOURS: list[int] = [1, 24, 72]
"""
Retry delay schedule (hours) indexed by retry_count.
retry_count=0 → wait 1h, retry_count=1 → wait 24h, retry_count=2 → wait 72h.
Beyond MAX_RETRIES the engine escalates, not retries.
"""

LOW_RISK_RETRY_THRESHOLD_PAISE: int = 50_000
"""
₹500 in paise. Small-ticket subscription tiers under ₹500 are treated as
low-risk for an immediate retry because the cost of an extra declined attempt
is negligible relative to the recovery value (no auth fee, no customer impact
beyond one more bank request).
"""

# Codes that are permanently unrecoverable — must never be retried.
# These are a subset of hard declines; other hard declines get a reminder.
PERMANENTLY_UNRECOVERABLE_CODES: frozenset[str] = HARD_PERMANENT_CODES

# Hard-decline codes where the fix is user-driven (card update).
# Default for hard declines not in PERMANENTLY_UNRECOVERABLE_CODES.
HARD_DECLINE_DEFAULT_DECISION = "send_reminder"


# ─────────────────────────────────────────────────────────────────────────────
# Rule definitions (named tuples for readability in test assertions)
# ─────────────────────────────────────────────────────────────────────────────

RULES = {
    "rule_1_stale_stop": (
        "Too stale to recover; stop per NO_CONTACT_AFTER_DAYS={} day policy.".format(NO_CONTACT_AFTER_DAYS)
    ),
    "rule_2_hard_permanent_stop": (
        "Card permanently unusable ({}); further attempts pointless and potentially harmful.".format(
            ", ".join(sorted(PERMANENTLY_UNRECOVERABLE_CODES))
        )
    ),
    "rule_3_hard_other_remind": (
        "Hard decline requires user action (card update/replacement); system cannot self-recover — send reminder."
    ),
    "rule_4_soft_max_retries_escalate": (
        "Soft decline but retry_count >= MAX_RETRIES={}; "
        "max retries exhausted — escalate to human/dunning flow.".format(MAX_RETRIES)
    ),
    "rule_5_soft_low_amount_retry_now": (
        "Soft decline, first attempt, amount <= ₹{:.0f}; "
        "low-risk immediate retry for small-ticket subscription.".format(LOW_RISK_RETRY_THRESHOLD_PAISE / 100)
    ),
    "rule_6_soft_retry_scheduled": (
        "Transient soft decline; schedule retry with exponential backoff (RETRY_BACKOFF_HOURS={}).".format(
            RETRY_BACKOFF_HOURS
        )
    ),
}


def _current_utc() -> datetime:
    value = os.getenv("RECOVA_EVAL_NOW")
    return datetime.fromisoformat(value) if value else datetime.now(timezone.utc)


def guard_safe_fallback(proposal, rules_action: str, retry_at, context):
    """Return repaired rules fallback when valid, otherwise stop on substantive bounds."""
    from recova.guard import repair_timing

    fallback = type(proposal)(action=rules_action, retry_at=retry_at, rationale="guard-safe fallback")
    fallback, result, repair = repair_timing(fallback, context)
    if result.allowed:
        return rules_action, fallback.retry_at, result, repair
    safe_stop = type(proposal)(action="stop", retry_at=None, rationale="sanitized safe fallback")
    _, stop_result, _ = repair_timing(safe_stop, context)
    return "stop", None, stop_result, None


def decide(classification_id: int) -> Optional[int]:
    """
    Evaluate rules against a classification and write a decision to the DB.

    Returns the decision row id, or None if the classification is not found.
    """
    cls_row = db.get_classification(classification_id)
    if cls_row is None:
        logger.error("[decision] Classification %d not found", classification_id)
        return None

    # Fetch the originating payment event for context
    event = db.get_payment_event(cls_row["payment_event_id"])
    if event is None:
        logger.error("[decision] Payment event %d not found", cls_row["payment_event_id"])
        return None

    classification: str = cls_row["classification"]
    error_code: Optional[str] = cls_row["error_code"]
    amount: int = event["amount"] or 0
    subscription_id: Optional[str] = event["subscription_id"] or f"evt_{event['id']}"
    event_created_at: str = event["created_at"]

    # Derive retry count from the audit log (no separate counter column)
    retry_count: int = db.get_retry_count(subscription_id)

    # Parse event age
    event_age_days = _event_age_days(event_created_at)

    decision, rule_triggered, retry_at = _evaluate_rules(
        classification=classification,
        error_code=error_code,
        amount=amount,
        retry_count=retry_count,
        event_age_days=event_age_days,
    )

    rule_explanation = RULES[rule_triggered]

    decision_id = db.insert_decision(
        {
            "classification_id": classification_id,
            "decision": decision,
            "retry_at": retry_at.isoformat() if retry_at else None,
            "rule_triggered": rule_triggered,
            "rule_explanation": rule_explanation,
            "rule_decision": decision,
            "final_decision": decision,
            "decision_source": "rules",
        }
    )

    mode = os.getenv("DECISION_MODE", "rules").lower()
    llm_decision = None
    violations: list[str] = []
    source = "rules"
    citation_total = citation_valid = 0
    if mode in {"llm", "hybrid", "rules_guarded"}:
        context = None
        try:
            from recova.agent import InterventionAdvisor
            from recova.guard import GuardContext
            from recova.llm.providers import provider_from_env
            from recova.rag import policy_ids

            event_age_days = _event_age_days(event_created_at)
            now = _current_utc()
            with db.get_connection() as conn:
                contact_rows = conn.execute(
                    """SELECT executed_at FROM actions_log WHERE decision_id IN
                    (SELECT d.id FROM decisions d JOIN classifications c ON c.id=d.classification_id
                     JOIN payment_events p ON p.id=c.payment_event_id WHERE p.subscription_id=?)
                    AND action_type IN ('send_reminder','escalate_promise_to_pay')""",
                    (subscription_id,),
                ).fetchall()
            contact_timestamps = [
                (value if (value := datetime.fromisoformat(row["executed_at"])).tzinfo else value.replace(tzinfo=timezone.utc))
                for row in contact_rows
            ]
            contacts = sum(stamp >= now - timedelta(days=7) for stamp in contact_timestamps)
            context = GuardContext(
                classification,
                error_code,
                retry_count,
                event_age_days,
                contacts,
                now=now,
                known_policy_ids=policy_ids(),
                contact_timestamps=contact_timestamps,
            )
            if mode == "rules_guarded":
                from recova.agent import AgentProposal

                proposal = AgentProposal(action=decision, retry_at=retry_at, rationale="original rules baseline")
            else:
                advisor = InterventionAdvisor(provider_from_env())
                proposal = advisor.propose(dict(event), decision, context, decision_id=decision_id)
            # A retry action inherits the rules schedule when the advisor leaves retry_at unset.
            # Validate the effective action with that timestamp before applying the inheritance.
            if proposal.action == decision and proposal.retry_at is None:
                proposal.retry_at = retry_at
            llm_decision = proposal.action
            from recova.guard import action_violations, repair_timing

            repaired_proposal, guard_result, guard_repair = repair_timing(proposal, context)
            citation_total, citation_valid = guard_result.citation_total, guard_result.citation_valid
            violations = guard_result.violations
            repaired_proposal.policy_citations = guard_result.citation_ids
            if not action_violations(guard_result) or os.getenv("EVAL_GUARD_ENFORCEMENT", "true").lower() in {"0", "false", "no"}:
                final_decision = repaired_proposal.action
                final_retry_at = (
                    repaired_proposal.retry_at.isoformat()
                    if repaired_proposal.retry_at
                    else None
                )
                source = "rules_guarded" if mode == "rules_guarded" else ("llm" if mode == "llm" else "hybrid")
            else:
                fallback_action, fallback_at, fallback_result, fallback_repair = guard_safe_fallback(
                    proposal, decision, retry_at, context
                )
                if fallback_result.allowed:
                    final_decision = fallback_action
                    final_retry_at = fallback_at.isoformat() if fallback_at else None
                    guard_repair = fallback_repair
                else:
                    final_decision, final_retry_at = "stop", None
                    guard_repair = None
                    violations = [*violations, *fallback_result.violations]
                source = "rules_guarded" if mode == "rules_guarded" else "guard_override"
            db.update_decision_proposal(
                decision_id,
                {
                    "decision": final_decision,
                    "retry_at": final_retry_at,
                    "rule_decision": decision,
                    "llm_decision": llm_decision,
                    "final_decision": final_decision,
                    "decision_source": source,
                    "guard_violations_json": json.dumps(violations),
                    "citation_total": citation_total,
                    "citation_valid": citation_valid,
                    "guard_repair_json": json.dumps(guard_repair),
                },
            )
        except Exception as exc:
            logger.warning("[decision] LLM advisor failed; rules decision retained: %s", exc)
            fallback_action, fallback_retry_at = decision, retry_at.isoformat() if retry_at else None
            exception_violations = [f"LLM unavailable: {exc}"]
            if os.getenv("RECOVA_EVAL_NOW") and context is not None:
                from recova.agent import AgentProposal

                fallback_action, safe_retry_at, fallback_result, guard_repair = guard_safe_fallback(
                    AgentProposal(action=decision, retry_at=retry_at, rationale="LLM exception fallback"),
                    decision,
                    retry_at,
                    context,
                )
                fallback_retry_at = safe_retry_at.isoformat() if safe_retry_at else None
                if fallback_action != decision:
                    exception_violations.append("rules fallback violated bounds; stopped safely")
            db.update_decision_proposal(
                decision_id,
                {
                    "decision": fallback_action,
                    "retry_at": fallback_retry_at,
                    "rule_decision": decision,
                    "llm_decision": llm_decision,
                    "final_decision": fallback_action,
                    "decision_source": "guard_override",
                    "guard_violations_json": json.dumps(exception_violations),
                    "citation_total": citation_total,
                    "citation_valid": citation_valid,
                    "guard_repair_json": json.dumps(guard_repair),
                },
            )

    logger.info(
        "[decision] classification=%d → %s via %s (retry_count=%d, age=%.1fd)",
        classification_id,
        decision,
        rule_triggered,
        retry_count,
        event_age_days,
    )
    return decision_id


def _evaluate_rules(
    classification: str,
    error_code: Optional[str],
    amount: int,
    retry_count: int,
    event_age_days: float,
) -> tuple[str, str, Optional[datetime]]:
    """
    Returns (decision, rule_triggered, retry_at).
    Rules evaluated in precedence order — first match wins.
    """

    # ── Rule 1: Stale event — checked first, unconditionally ─────────────────
    # A stale event must never trigger a retry or reminder regardless of
    # decline type. Policy takes priority over recovery attempt.
    if event_age_days > NO_CONTACT_AFTER_DAYS:
        return "stop", "rule_1_stale_stop", None

    # ── Rule 2: Permanently unrecoverable hard declines ───────────────────────
    # These codes mean the card will never work again; retrying is harmful.
    if classification == "hard" and error_code in PERMANENTLY_UNRECOVERABLE_CODES:
        return "stop", "rule_2_hard_permanent_stop", None

    # ── Rule 3: All other hard declines ───────────────────────────────────────
    # Card issue that requires the user to act (update card, replace card).
    # System cannot self-recover — send a reminder, never retry.
    if classification == "hard":
        return "send_reminder", "rule_3_hard_other_remind", None

    # ── Rules 4-6 apply only to soft declines ────────────────────────────────

    # ── Rule 4: Max retries exhausted ────────────────────────────────────────
    if retry_count >= MAX_RETRIES:
        return "escalate_promise_to_pay", "rule_4_soft_max_retries_escalate", None

    # ── Rule 5: Low-risk immediate retry (small amount, first attempt) ────────
    if retry_count == 0 and amount <= LOW_RISK_RETRY_THRESHOLD_PAISE:
        return "retry_now", "rule_5_soft_low_amount_retry_now", None

    # ── Rule 6: Scheduled retry with backoff (catch-all for remaining soft) ───
    backoff_index = min(retry_count, len(RETRY_BACKOFF_HOURS) - 1)
    delay_hours = RETRY_BACKOFF_HOURS[backoff_index]
    retry_at = _current_utc() + timedelta(hours=delay_hours)
    return "retry_scheduled", "rule_6_soft_retry_scheduled", retry_at


def _event_age_days(created_at_str: str) -> float:
    """Return float days since event was created. Handles both tz-aware and naive strings."""
    try:
        # SQLite CURRENT_TIMESTAMP is naive UTC
        if created_at_str.endswith("Z") or "+" in created_at_str:
            dt = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(created_at_str).replace(tzinfo=timezone.utc)
        return (_current_utc() - dt).total_seconds() / 86400
    except Exception:
        return 0.0
