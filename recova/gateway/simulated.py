import random

from recova.gateway.base import RetryResult


class SimulatedGateway:
    """Seeded offline gateway. Outcomes are reproducible for a given seed."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def retry_payment(self, payment_id: str) -> RetryResult:
        return RetryResult(payment_id=payment_id, status="captured" if self.rng.random() < .25 else "failed", simulated=True)

    def create_payment_link(self, payment_id: str, amount: int) -> str:
        return f"https://payments.example.invalid/{payment_id}?amount={amount}"

    def send_notification(self, channel: str, payload: dict) -> bool:
        return True
