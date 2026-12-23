"""Deterministic LLM proposal policy guard."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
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


@dataclass
class GuardResult:
    allowed: bool
    violations: list[str]
    citation_ids: list[str]
    citation_total: int
    citation_valid: int
    invalid_citations: list[str]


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
    if action in RETRY_ACTIONS and retry_at is not None:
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
    if action in CONTACT_ACTIONS and context.contacts_this_week >= MAX_CONTACTS_PER_WEEK:
        violations.append("maximum contacts this week reached")
    if action in CONTACT_ACTIONS and (context.now.hour >= QUIET_HOURS_START or context.now.hour < QUIET_HOURS_END):
        violations.append("contact proposed during quiet hours")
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
