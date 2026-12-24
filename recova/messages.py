"""Constrained channel-specific dunning copy generation and validation."""
import re
from typing import Literal
from pydantic import BaseModel
from recova.llm import LLMProvider


class MessageOutput(BaseModel):
    text: str


class MessageResult(BaseModel):
    channel: Literal["email", "sms", "crm_ticket"]
    text: str
    fallback_used: bool
    validation_errors: list[str]


LIMITS = {"email": 1000, "sms": 320, "crm_ticket": 1500}
_FORBIDDEN = (re.compile(r"\b(discount|offer|free|coupon|promo(?:tion)?|save|special price)\b", re.I),
              re.compile(r"\b(sue|lawsuit|legal action|lawyer|prosecut(?:e|ion))\b", re.I))
_SENSITIVE = (re.compile(r"\b\d{12,19}\b"), re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I),
              re.compile(r"\b\+?\d[\d ()-]{8,}\d\b"),
              re.compile(r"\b(account|routing|bank) number\s*[:#-]?\s*\d+", re.I),
              re.compile(r"\b(address|street|apartment)\s*[:#-]", re.I))


def validate_message(channel: str, text: str) -> list[str]:
    errors: list[str] = []
    if channel not in LIMITS:
        return ["unsupported channel"]
    if len(text) > LIMITS[channel]:
        errors.append(f"message exceeds {LIMITS[channel]} characters")
    if "{{PAYMENT_LINK}}" not in text:
        errors.append("required {{PAYMENT_LINK}} token missing")
    if any(pattern.search(text) for pattern in _FORBIDDEN[0:1]):
        errors.append("invented discount or offer language")
    if any(pattern.search(text) for pattern in _FORBIDDEN[1:]):
        errors.append("legal threat language")
    if any(pattern.search(text) for pattern in _SENSITIVE):
        errors.append("sensitive customer data included")
    return errors


def _fallback(channel: str, first_name: str, segment: str) -> str:
    name = first_name.strip() or "there"
    tone = {
        "high_value": "We appreciate your membership. ",
        "at_risk": "We are here to help you get this sorted. ",
    }.get(segment, "")
    if channel == "email":
        return f"Hello {name}, {tone}we could not process your payment. Please review it here: {{{{PAYMENT_LINK}}}}"
    if channel == "sms":
        return f"Hi {name}, {tone}your payment needs attention. Review it here: {{{{PAYMENT_LINK}}}}"
    return f"Customer {name}: {tone}payment follow-up required. Link: {{{{PAYMENT_LINK}}}}"


def generate_message(provider: LLMProvider, channel: Literal["email", "sms", "crm_ticket"],
                     *, first_name: str, segment: str, amount_text: str = "subscription payment",
                     event_id: int | None = None) -> MessageResult:
    tone = {"high_value": "warm and attentive", "at_risk": "supportive and reassuring"}.get(segment, "clear and friendly")
    errors: list[str] = []
    for attempt in range(2):
        completion = provider.complete_json(
            "Write compliant payment recovery text. Do not add discounts, offers, threats, or sensitive data. "
            "Include the literal {{PAYMENT_LINK}} token. Return a JSON object with text.",
            [{"role": "user", "content": f"channel={channel}; tone={tone}; first_name={first_name}; amount={amount_text}; attempt={attempt + 1}"}],
            MessageOutput, purpose=f"dunning_message_{channel}", event_id=event_id)
        errors = validate_message(channel, completion.value.text)
        if not errors:
            return MessageResult(channel=channel, text=completion.value.text,
                                 fallback_used=False, validation_errors=[])
    fallback = _fallback(channel, first_name, segment)
    final_errors = validate_message(channel, fallback)
    return MessageResult(channel=channel, text=fallback, fallback_used=True, validation_errors=final_errors)
