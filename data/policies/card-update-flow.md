# Card Update Flow

[RC-CARD-01] For an expired card, ask the customer to update the payment method through the approved payment link.
[RC-CARD-02] For lost or stolen cards, never retry the card credential.
[RC-CARD-03] For pickup-card instructions, stop retries and route to the safe card-update path.
[RC-CARD-04] For invalid card details, request customer correction without repeating sensitive values.
[RC-CARD-05] Never ask a customer to send full card data by email, SMS, or CRM note.
[RC-CARD-06] Do not include full card numbers or security codes in automated messages.
[RC-CARD-07] A reminder does not change a permanent decline into a retryable decline.
[RC-CARD-08] A replacement card must be supplied through the authorized payment interface.
[RC-CARD-09] Wait for a new payment event after the customer updates their payment method.
[RC-CARD-10] Do not assume an update succeeded based on a click or message acknowledgement.
[RC-CARD-11] Keep card-update instructions generic and avoid diagnosing issuer fraud controls.
[RC-CARD-12] Escalate suspected fraud through the designated secure path.
[RC-CARD-13] Preserve the decline code and action rationale in the audit trail.
[RC-CARD-14] Use the same contact frequency and quiet-hour limits as other recovery cases.
[RC-CARD-15] The deterministic permanent-code list controls the stop decision.
