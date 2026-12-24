# Subscription Recovery

[RC-SUB-01] Use subscription_id as the required grouping key for retry history.
[RC-SUB-02] Count prior retries from the immutable actions audit chain.
[RC-SUB-03] Do not create a retry for a subscription that is no longer active.
[RC-SUB-04] A subscription may have only one active recovery episode per failed payment.
[RC-SUB-05] Deduplicate repeated delivery by stable event_id before running recovery.
[RC-SUB-06] A captured payment closes only the matching payment or subscription episode.
[RC-SUB-07] Do not infer subscription identity from customer identity alone.
[RC-SUB-08] Preserve currency and amount from the failed-payment event.
[RC-SUB-09] Route missing subscription context to intake rejection or human review.
[RC-SUB-10] Do not change subscription terms during automated payment recovery.
[RC-SUB-11] Link each classification, decision, and action to its originating event.
[RC-SUB-12] Record every proposed and final decision separately when LLM mode is active.
[RC-SUB-13] Use the rules verdict if the LLM or provider is unavailable.
[RC-SUB-14] No hidden simulator ground truth is available to decision tools.
[RC-SUB-15] Use customer history only when it is present in the audit or subscription store.
