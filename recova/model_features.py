"""Feature contract for the recovery model; labels and simulator internals stay separate."""
FEATURE_COLUMNS = [
    "decline_subtype",
    "amount_bucket",
    "retry_count",
    "retry_delay_hours",
    "day_of_month",
    "hour",
    "days_since_failure",
    "customer_tenure_days",
    "past_failure_count",
    "customer_segment",
]
TARGET_COLUMN = "recovered"
TIMESTAMP_COLUMN = "timestamp"
FORBIDDEN_FEATURE_TOKENS = ("ground_truth", "probability", "simulator", "hidden", "outcome_source")
