"""Deterministic LLM proposal policy guard."""
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from recova.policy_config import (ACTIONS, CONTACT_ACTIONS, HARD_PERMANENT_CODES,
                                  MAX_CONTACTS_PER_WEEK, MAX_RETRIES, MIN_RETRY_SPACING_HOURS,
                                  QUIET_HOURS_END, QUIET_HOURS_START, RETRY_ACTIONS, STALE_DAYS)


@dataclass
class GuardContext:
    classification: str
    error_code: str | None
    retry_count: int
    event_age_days: float
    contacts_this_week: int = 0
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    known_policy_ids: set[str] | None = None
    contact_timestamps: list[datetime] = field(default_factory=list)


@dataclass
class GuardResult:
    allowed: bool
    violations: list[str]
    citation_ids: list[str]
    citation_total: int
    citation_valid: int
    invalid_citations: list[str]


def action_violations(result: GuardResult) -> list[str]:
    """Return violations that should block the proposed action, excluding citations and timing."""
    return [
        violation for violation in result.violations
        if violation not in {
            "retry spacing is below minimum",
            "action proposed during quiet hours",
            "maximum contacts this week reached",
        }
        and not violation.startswith("unverifiable policy citation:")
    ]


def validate(proposal, context: GuardContext) -> GuardResult:
    action = getattr(proposal, "action", None)
    violations: list[str] = []
    if action not in ACTIONS:
        violations.append("action is not an allowed recovery action")
    if context.event_age_days > STALE_DAYS and action != "stop":
        violations.append("event is stale beyond the 14 day bound")
    if action in RETRY_ACTIONS and context.retry_count >= MAX_RETRIES:
        violations.append("maximum retry count reached")
    if (action in RETRY_ACTIONS and context.classification == "hard" and
            context.error_code in HARD_PERMANENT_CODES):
        violations.append("hard permanent decline cannot be retried")
    elif action in RETRY_ACTIONS and context.classification == "hard":
        violations.append("hard decline requires customer action and cannot be retried")
    retry_at = getattr(proposal, "retry_at", None)
    if action in RETRY_ACTIONS:
        if retry_at is None:
            violations.append("retry spacing is below minimum")
        if isinstance(retry_at, str):
            try:
                retry_at = datetime.fromisoformat(retry_at)
            except ValueError:
                violations.append("retry_at is invalid")
                retry_at = None
        if retry_at is not None:
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            if retry_at < context.now + timedelta(hours=MIN_RETRY_SPACING_HOURS):
                violations.append("retry spacing is below minimum")
    action_at = retry_at if isinstance(retry_at, datetime) else context.now
    active_contacts = (
        sum(stamp >= action_at - timedelta(days=7) for stamp in context.contact_timestamps)
        if context.contact_timestamps
        else (0 if action_at >= context.now + timedelta(days=7) else context.contacts_this_week)
    )
    if action in CONTACT_ACTIONS and active_contacts >= MAX_CONTACTS_PER_WEEK:
        violations.append("maximum contacts this week reached")
    if action in CONTACT_ACTIONS or action in RETRY_ACTIONS:
        if action_at.hour >= QUIET_HOURS_START or action_at.hour < QUIET_HOURS_END:
            violations.append("action proposed during quiet hours")
    citations = list(getattr(proposal, "policy_citations", []) or [])
    valid_citations: list[str] = []
    invalid_citations: list[str] = []
    for citation in citations:
        if context.known_policy_ids is None or citation not in context.known_policy_ids:
            invalid_citations.append(citation)
            violations.append(f"unverifiable policy citation: {citation}")
        else:
            valid_citations.append(citation)
    if hasattr(proposal, "policy_citations"):
        proposal.policy_citations = valid_citations
    return GuardResult(not violations, violations, valid_citations, len(citations),
                       len(valid_citations), invalid_citations)


def repair_timing(proposal, context: GuardContext) -> tuple[object, GuardResult, dict | None]:
    """Defer timing-only violations to the earliest allowed UTC instant."""
    result = validate(proposal, context)
    timing_errors = {
        "retry spacing is below minimum",
        "action proposed during quiet hours",
        "maximum contacts this week reached",
    }
    if not timing_errors.intersection(result.violations):
        return proposal, result, None

    original = getattr(proposal, "retry_at", None) or context.now
    if isinstance(original, str):
        original = datetime.fromisoformat(original)
    if original.tzinfo is None:
        original = original.replace(tzinfo=timezone.utc)
    repaired = original
    action = getattr(proposal, "action", None)
    if action in RETRY_ACTIONS:
        repaired = max(repaired, context.now + timedelta(hours=MIN_RETRY_SPACING_HOURS))
    if action in CONTACT_ACTIONS:
        timestamps = sorted(context.contact_timestamps)
        if not timestamps and context.contacts_this_week >= MAX_CONTACTS_PER_WEEK:
            repaired = max(repaired, context.now + timedelta(days=7, microseconds=1))
        while timestamps and sum(stamp >= repaired - timedelta(days=7) for stamp in timestamps) >= MAX_CONTACTS_PER_WEEK:
            oldest_active = min(stamp for stamp in timestamps if stamp >= repaired - timedelta(days=7))
            repaired = max(repaired, oldest_active + timedelta(days=7, microseconds=1))
    if action in CONTACT_ACTIONS or action in RETRY_ACTIONS:
        local_time = repaired.timetz().replace(tzinfo=None)
        if local_time >= time(QUIET_HOURS_START) or local_time < time(QUIET_HOURS_END):
            next_allowed = repaired.replace(hour=QUIET_HOURS_END, minute=0, second=0, microsecond=0)
            if local_time >= time(QUIET_HOURS_START):
                next_allowed += timedelta(days=1)
            repaired = next_allowed

    repaired_proposal = type(proposal).model_validate(proposal.model_dump())
    repaired_proposal.retry_at = repaired
    if repaired > context.now and action == "retry_now":
        repaired_proposal.action = "retry_scheduled"
    repaired_result = validate(repaired_proposal, context)
    repair = {
        "original_timestamp": original.isoformat(),
        "repaired_timestamp": repaired.isoformat(),
        "reason": [failure for failure in result.violations if failure in timing_errors],
    }
    return repaired_proposal, repaired_result, repair
