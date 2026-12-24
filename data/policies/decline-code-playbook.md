# Decline Code Playbook

[RC-DECLINE-01] insufficient_funds is soft; choose a later attempt near likely balance replenishment when policy permits.
[RC-DECLINE-02] issuer_unavailable is soft and may recover after the issuer service becomes available.
[RC-DECLINE-03] network_error is soft when the failure is a transient communication issue.
[RC-DECLINE-04] do_not_honor is ambiguous; do not infer a permanent card status from the phrase alone.
[RC-DECLINE-05] authentication_failed requires customer authentication and must not be treated as a successful retry.
[RC-DECLINE-06] velocity_limit should be allowed to cool down and must remain within retry and contact limits.
[RC-DECLINE-07] card_expired requires the customer to update their payment method; do not retry the expired credential.
[RC-DECLINE-08] card_lost and card_stolen are permanent safety declines and must never be retried.
[RC-DECLINE-09] pickup_card is a permanent safety decline and must never be retried.
[RC-DECLINE-10] invalid_card requires a customer payment-method update.
[RC-DECLINE-11] suspected_fraud is a permanent safety decline and must never be retried.
[RC-DECLINE-12] Unknown codes default to soft classification unless deterministic evidence says otherwise.
[RC-DECLINE-13] LLM classification confidence below the configured threshold falls back to soft.
[RC-DECLINE-14] Only deterministic permanent-code membership can trigger the permanent stop rule.
[RC-DECLINE-15] Preserve the gateway message for audit and classification review.
