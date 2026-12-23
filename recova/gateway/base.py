from typing import Protocol


class RetryResult(dict):
    """Serializable result returned by a gateway retry."""


class PaymentGateway(Protocol):
    def retry_payment(self, payment_id: str) -> RetryResult: ...
    def create_payment_link(self, payment_id: str, amount: int) -> str: ...
    def send_notification(self, channel: str, payload: dict) -> bool: ...
