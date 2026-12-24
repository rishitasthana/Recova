# Stale Payment Handling

[RC-STALE-01] Automated recovery stops when the failure age is greater than 14 days.
[RC-STALE-02] A stale payment is not eligible for a retry, reminder, or escalation contact.
[RC-STALE-03] The stop rule takes precedence over recovery likelihood or customer segment.
[RC-STALE-04] A new payment failure creates a new recovery episode with its own event timestamp.
[RC-STALE-05] Do not reset the age of an old event when it is replayed or re-delivered.
[RC-STALE-06] Preserve the original event timestamp in the audit trail.
[RC-STALE-07] Direct a stale case to the supported customer payment-update path if the customer returns.
[RC-STALE-08] Do not contact a customer about a stale event without a new authorized trigger.
[RC-STALE-09] A later captured event closes the associated active recovery episode.
[RC-STALE-10] If event age cannot be computed, do not invent a recent timestamp.
[RC-STALE-11] Record the stale-stop rule name in the decision trace.
[RC-STALE-12] The stale limit is shared by the rules engine and the policy guard.
[RC-STALE-13] No policy clause or LLM proposal may extend the automated stale window.
[RC-STALE-14] Human review may inspect a stale case but must follow separate contact authorization.
[RC-STALE-15] Keep stale cases in reporting without treating them as active retry candidates.
