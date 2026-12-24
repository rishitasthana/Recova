# Contact Frequency Quiet Hours

[RC-CONTACT-01] Allow no more than 2 customer contacts in a rolling seven-day period.
[RC-CONTACT-02] Quiet hours run from 21:00 through 08:00 in the configured customer timezone.
[RC-CONTACT-03] The contact count includes reminders and escalation contacts sent to the customer.
[RC-CONTACT-04] A failed delivery still counts when the system records that a contact was attempted.
[RC-CONTACT-05] Do not send duplicate messages for the same decision and channel.
[RC-CONTACT-06] A customer-initiated conversation does not authorize unrelated outbound messages.
[RC-CONTACT-07] If timezone is unknown, defer contact for human review rather than guessing.
[RC-CONTACT-08] The guard blocks contact proposals during quiet hours.
[RC-CONTACT-09] Respect a recorded opt-out before scheduling another message.
[RC-CONTACT-10] Use the least intrusive channel that is available and authorized.
[RC-CONTACT-11] Do not send a reminder if the payment has already been captured.
[RC-CONTACT-12] Record channel and timestamp for every attempted customer contact.
[RC-CONTACT-13] Do not split one reminder into multiple messages to evade the contact cap.
[RC-CONTACT-14] A policy citation cannot override the numeric contact limit.
[RC-CONTACT-15] Escalation contacts count toward the same weekly limit.
