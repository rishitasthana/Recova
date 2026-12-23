"""Central deterministic policy bounds shared by rules and the guard."""
MAX_RETRIES = 3
STALE_DAYS = 14
MIN_RETRY_SPACING_HOURS = 24
MAX_CONTACTS_PER_WEEK = 2
QUIET_HOURS_START = 21
QUIET_HOURS_END = 8
HARD_PERMANENT_CODES = frozenset({"card_lost", "card_stolen", "pickup_card", "suspected_fraud",
                                  "card_blacklisted", "lost_card", "stolen_card"})
RETRY_ACTIONS = frozenset({"retry_now", "retry_scheduled"})
CONTACT_ACTIONS = frozenset({"send_reminder", "escalate_promise_to_pay"})
ACTIONS = frozenset({"retry_now", "retry_scheduled", "send_reminder", "escalate_promise_to_pay", "stop"})
