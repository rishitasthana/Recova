# Escalation Criteria

[RC-ESCALATE-01] Escalate to a human after the retry cap is exhausted.
[RC-ESCALATE-02] Escalate when payment context is contradictory or insufficient for a safe action.
[RC-ESCALATE-03] Escalate a customer request for a payment arrangement to an authorized human workflow.
[RC-ESCALATE-04] Do not promise a payment plan or fee waiver unless a verified policy authorizes it.
[RC-ESCALATE-05] An escalation record includes the payment, subscription, rule verdict, and prior outcomes.
[RC-ESCALATE-06] Escalation does not authorize another retry.
[RC-ESCALATE-07] Prioritize higher-value accounts for human review without changing safety limits.
[RC-ESCALATE-08] Keep the customer-facing explanation concise and neutral.
[RC-ESCALATE-09] Do not disclose internal risk scores or hidden simulator information.
[RC-ESCALATE-10] Route suspected fraud or permanent card declines to the defined specialist path.
[RC-ESCALATE-11] A human reviewer must be able to replay the recorded decision and tool trace.
[RC-ESCALATE-12] Record the reason for escalation using a stable rule or policy clause ID.
[RC-ESCALATE-13] If the agent is unavailable, retain the deterministic rules-engine verdict.
[RC-ESCALATE-14] An escalation contact counts toward customer contact-frequency limits.
[RC-ESCALATE-15] Never use urgency or threats to pressure a customer during escalation.
