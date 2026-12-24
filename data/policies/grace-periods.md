# Grace Periods

[RC-GRACE-01] An active grace period allows service to continue while recovery is attempted.
[RC-GRACE-02] Grace does not authorize retries beyond the configured retry cap.
[RC-GRACE-03] Customer communication must state the payment issue plainly without promising uninterrupted service.
[RC-GRACE-04] A captured payment resolves the current failed-payment recovery episode.
[RC-GRACE-05] A grace-period end date must come from subscription policy data, never be invented by the agent.
[RC-GRACE-06] Do not state a deadline if no verified deadline is available in the subscription record.
[RC-GRACE-07] Escalate when the customer needs a human explanation of their grace status.
[RC-GRACE-08] Apply the same grace rules consistently across customer segments.
[RC-GRACE-09] A grace period is not permission to contact outside allowed hours.
[RC-GRACE-10] Record any grace-period information used in a decision trace.
[RC-GRACE-11] Do not represent a reminder as a suspension or cancellation notice.
[RC-GRACE-12] Follow the stored subscription status when deciding whether recovery remains active.
[RC-GRACE-13] When grace data is missing, use neutral language and request support review.
[RC-GRACE-14] No grace period changes the hard-permanent decline safety rule.
[RC-GRACE-15] The rules engine remains the source of truth for automated recovery eligibility.
