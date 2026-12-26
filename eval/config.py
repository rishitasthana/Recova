"""Evaluation economic assumptions; harm penalties intentionally default to zero."""

RETRY_COST_PAISE = 500
CONTACT_COST_PAISE = 100

# ASSUMPTIONS only: optional illustrative harm penalties, not measurements.
BOUND_VIOLATION_PENALTY_PAISE = 0
EXCESS_CONTACT_PENALTY_PAISE = 0
HARD_PERMANENT_RETRY_PENALTY_PAISE = 0

# ASSUMPTIONS for --estimate, deliberately high. Replace with measured values after a small real run.
EST_REQUESTS_PER_DECISION = 7  # six single tool calls, then the answer
EST_BASE_INPUT_TOKENS = 1200  # system prompt, tool schemas, and event
EST_INPUT_GROWTH_PER_REQUEST = 300  # each tool result is resent on every later request
EST_OUTPUT_TOKENS_PER_REQUEST = 300
EST_MAX_ATTEMPTS = 3  # complete_json retries invalid output up to three times
EST_CLASSIFIER_INPUT_TOKENS = 400  # one request per labelled message
EST_CLASSIFIER_OUTPUT_TOKENS = 150
EST_DECISIONS_GUARDED = 5  # three retries, one contact, and a stop
EST_DECISIONS_UNGUARDED = 15  # llm_only can loop until the episode step limit
