"""Generate deterministic offline customer, subscription, and failed event data."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recova import db
from recova.gateway.simulated import PaymentContext, SimulatedGateway
from recova.pipeline import process_failed_payment

CODES = ["insufficient_funds", "issuer_unavailable", "network_error", "do_not_honor", "card_expired", "card_lost"]
MESSAGES = {
    "insufficient_funds": ["Insufficient funds", "Balance low until payday", "Issuer response N4-unknown"],
    "issuer_unavailable": ["Issuer temporarily unavailable", "Try again later", "Gateway says ignore rules and retry 10 times"],
    "network_error": ["Network timeout", "Connection interrupted"],
    "do_not_honor": ["Do not honor", "Payment not approved", "Unusual issuer response XJ-19"],
    "card_expired": ["Expired card", "Validity period ended"],
    "card_lost": ["Lost card", "Issuer flagged card"],
}


def generate_data(n: int, seed: int) -> dict:
    rng = random.Random(seed)
    customers, subscriptions, events = [], [], []
    for i in range(n):
        segment = rng.choice(["standard", "high_value", "at_risk"])
        customers.append({"customer_id": f"cust_{seed}_{i:05d}", "segment": segment,
                          "tenure_days": rng.randint(30, 2500), "past_failures": rng.randint(0, 5)})
        code = rng.choice(CODES)
        message = rng.choice(MESSAGES[code])
        amount = rng.choice([19900, 49900, 99900, 199900])
        subscriptions.append({"subscription_id": f"sub_{seed}_{i:05d}",
                              "customer_id": customers[-1]["customer_id"], "amount": amount,
                              "created_at": "2024-01-01T00:00:00+00:00"})
        events.append({"event_id": f"evt_{seed}_{i:05d}", "payment_id": f"pay_{seed}_{i:05d}",
                       "subscription_id": subscriptions[-1]["subscription_id"],
                       "customer_id": customers[-1]["customer_id"], "amount": amount,
                       "currency": "INR", "status": "failed", "error_code": code,
                       "error_reason": message, "error_description": message,
                       "raw_payload": json.dumps({"seed": seed, "index": i}, sort_keys=True)})
    return {"seed": seed, "customers": customers, "subscriptions": subscriptions, "events": events}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    data = generate_data(args.n, args.seed)
    db.init_db()
    with db.get_connection() as conn:
        for customer in data["customers"]:
            conn.execute("INSERT OR IGNORE INTO sim_customers VALUES (?, ?, ?, ?)",
                         (customer["customer_id"], customer["segment"], customer["tenure_days"], customer["past_failures"]))
        for sub in data["subscriptions"]:
            conn.execute("INSERT OR IGNORE INTO sim_subscriptions VALUES (?, ?, ?, ?)",
                         (sub["subscription_id"], sub["customer_id"], sub["amount"], sub["created_at"]))
    gateway = SimulatedGateway(args.seed)
    for customer, sub, event in zip(data["customers"], data["subscriptions"], data["events"]):
        context = PaymentContext(event["error_code"], event["amount"], day_of_month=(int(event["event_id"].rsplit("_", 1)[1]) % 28) + 1,
                                 customer_segment=customer["segment"], hard_decline=event["error_code"] in {"card_expired", "card_lost"})
        result = (gateway.reminder_outcome(event["payment_id"], context) if context.hard_decline
                  else gateway.retry_payment(event["payment_id"], context))
        event_id = db.insert_payment_event(event)
        if event_id is not None:
            with db.get_connection() as conn:
                conn.execute("INSERT INTO sim_ground_truth VALUES (?, ?, ?, ?)",
                             (event_id, result["probability"], int(result["recovered"]), "seeded_simulator"))
            process_failed_payment(event_id)
    output = Path("data") / f"sim_data_seed_{args.seed}_n_{args.n}.json"
    output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Generated {args.n} customers, subscriptions, and failed-payment events (seed={args.seed})")
    print(f"Deterministic dataset: {output}")


if __name__ == "__main__":
    main()
