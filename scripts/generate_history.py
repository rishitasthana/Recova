"""Generate observed historical retry outcomes from the offline gateway simulator."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recova.gateway.simulated import PaymentContext, SimulatedGateway
from recova.model_features import FEATURE_COLUMNS, TARGET_COLUMN, TIMESTAMP_COLUMN

HISTORY_SEED_MIN = 50_000
HISTORY_SEED_MAX = 59_999
HISTORY_START = datetime(2020, 1, 1, tzinfo=timezone.utc)
HISTORY_END = datetime(2023, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
DECLINES = ["insufficient_funds", "issuer_unavailable", "do_not_honor", "network_error",
            "authentication_failed", "card_expired", "card_lost"]
SEGMENTS = ["standard", "high_value", "at_risk"]


def amount_bucket(amount: int) -> str:
    if amount < 50_000:
        return "low"
    if amount < 100_000:
        return "medium"
    return "high"


def generate_history(n: int, seed: int, output: str | Path | None = None) -> Path:
    if n < 100:
        raise ValueError("n must be at least 100 for chronological train/calibration/validation slices")
    if not HISTORY_SEED_MIN <= seed <= HISTORY_SEED_MAX:
        raise ValueError(f"history seeds must be in {HISTORY_SEED_MIN}..{HISTORY_SEED_MAX}")
    rng = random.Random(seed)
    gateway = SimulatedGateway(seed)
    span = int((HISTORY_END - HISTORY_START).total_seconds())
    rows: list[dict] = []
    for i in range(n):
        timestamp = HISTORY_START + timedelta(seconds=span * i // (n - 1))
        subtype = rng.choice(DECLINES)
        amount = rng.choice([19900, 49900, 79900, 99900, 149900, 249900])
        retry_count = rng.randrange(3)
        retry_delay_hours = rng.choice([24, 48, 72, 96, 168])
        day = timestamp.day
        segment = rng.choice(SEGMENTS)
        hard = subtype in {"card_expired", "card_lost"}
        context = PaymentContext(
            decline_subtype=subtype,
            amount=amount,
            retry_count=retry_count,
            retry_delay_days=retry_delay_hours // 24,
            day_of_month=day,
            customer_segment=segment,
            hard_decline=hard,
        )
        # Persist only the observed binary result. The simulator's probability is never saved.
        observed = gateway.retry_payment(f"history_{seed}_{i}", context)
        features = {
            "decline_subtype": subtype,
            "amount_bucket": amount_bucket(amount),
            "retry_count": retry_count,
            "retry_delay_hours": retry_delay_hours,
            "day_of_month": day,
            "hour": timestamp.hour,
            "days_since_failure": rng.randrange(15),
            "customer_tenure_days": rng.randint(30, 2500),
            "past_failure_count": rng.randrange(7),
            "customer_segment": segment,
            TIMESTAMP_COLUMN: timestamp.isoformat(),
            TARGET_COLUMN: int(observed["recovered"]),
        }
        rows.append(features)
    path = Path(output or f"data/recovery_history_seed_{seed}_n_{n}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [*FEATURE_COLUMNS, TIMESTAMP_COLUMN, TARGET_COLUMN]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=50_000)
    parser.add_argument("--output")
    args = parser.parse_args()
    path = generate_history(args.n, args.seed, args.output)
    print(f"Generated {args.n} observed retry outcomes (seed={args.seed}) -> {path}")
    print(f"Timestamp range: {HISTORY_START.isoformat()} through {HISTORY_END.isoformat()}")
    print("Persisted fields: model features, timestamp, recovered (no probability/ground-truth columns)")


if __name__ == "__main__":
    main()
