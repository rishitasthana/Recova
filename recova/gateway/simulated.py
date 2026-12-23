import random
from dataclasses import dataclass

from recova.gateway.base import RetryResult


@dataclass(frozen=True)
class PaymentContext:
    decline_subtype: str
    amount: int
    retry_count: int = 0
    retry_delay_days: int = 0
    day_of_month: int = 1
    customer_segment: str = "standard"
    hard_decline: bool = False


class SimulatedGateway:
    """Seeded offline gateway. Outcomes are reproducible for a given seed."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.seed = seed

    @staticmethod
    def recovery_probability(context: PaymentContext, *, after_reminder: bool = False) -> float:
        """Synthetic probability from documented simulator assumptions only."""
        if context.hard_decline:
            return 0.18 if after_reminder else 0.0
        bases = {"insufficient_funds": 0.25, "issuer_unavailable": 0.72,
                 "do_not_honor": 0.42, "network_error": 0.68,
                 "authentication_failed": 0.35, "unknown": 0.3}
        probability = bases.get(context.decline_subtype, 0.3)
        if context.decline_subtype == "insufficient_funds" and context.day_of_month in {1, 2, 3, 15, 16}:
            probability += 0.4
        probability += min(context.retry_delay_days, 4) * 0.035
        probability -= max(0, context.retry_count) * 0.08
        probability -= 0.12 if context.amount >= 100_000 else 0.0
        probability += {"high_value": 0.08, "at_risk": -0.06}.get(context.customer_segment, 0.0)
        return min(0.95, max(0.02, probability))

    def retry_payment(self, payment_id: str, context: PaymentContext | None = None) -> RetryResult:
        context = context or PaymentContext("unknown", 0)
        probability = self.recovery_probability(context)
        recovered = self.rng.random() < probability
        return RetryResult(payment_id=payment_id, status="captured" if recovered else "failed",
                           simulated=True, probability=probability, recovered=recovered)

    def reminder_outcome(self, payment_id: str, context: PaymentContext) -> RetryResult:
        probability = self.recovery_probability(context, after_reminder=True)
        recovered = self.rng.random() < probability
        return RetryResult(payment_id=payment_id, status="recovered" if recovered else "pending",
                           simulated=True, probability=probability, recovered=recovered)

    def create_payment_link(self, payment_id: str, amount: int) -> str:
        return f"https://payments.example.invalid/{payment_id}?amount={amount}"

    def send_notification(self, channel: str, payload: dict) -> bool:
        return True
