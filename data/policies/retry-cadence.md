# Retry Cadence

[RC-RETRY-01] Retry attempts are capped at 3 per subscription; the counter includes every retry action in the audit chain.
[RC-RETRY-02] The original failed payment is attempt zero and does not consume a retry.
[RC-RETRY-03] Scheduled retry attempts are separated by at least 1 hour; the rules schedule may use longer subtype-specific delays.
[RC-RETRY-04] A retry is permitted only when the decline classification and payment state remain eligible.
[RC-RETRY-05] A retry scheduled for a later time must store its intended UTC timestamp in the decision record.
[RC-RETRY-06] Do not retry a payment after a later captured event has resolved the failure.
[RC-RETRY-07] A retry failure is recorded as an action outcome and counts toward the subscription limit.
[RC-RETRY-08] After the retry cap is reached, use the rules-engine escalation verdict.
[RC-RETRY-09] A transient gateway error can be retried only within the cap and spacing bounds.
[RC-RETRY-10] Do not infer that a retry succeeded from a provider acknowledgement alone; await a captured event.
[RC-RETRY-11] An immediate retry is allowed only when the deterministic rules explicitly select retry_now.
[RC-RETRY-12] Timing-only violations are deferred to the earliest allowed time; substantive ineligibility still stops the retry.
[RC-RETRY-13] Retry payloads must refer to the original payment and subscription context.
[RC-RETRY-14] Never increase the charge amount during recovery.
[RC-RETRY-15] Use the payment currency recorded on the event.
