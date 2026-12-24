# Audit And Human Review

[RC-AUDIT-01] Store the original payment event before classification.
[RC-AUDIT-02] Store deterministic rule decisions separately from LLM proposals.
[RC-AUDIT-03] Record guard violations and the final source for each decision.
[RC-AUDIT-04] Store agent tool names, arguments, and results in step order.
[RC-AUDIT-05] Store provider name, model, prompt hash, usage, latency, and validation status.
[RC-AUDIT-06] Never store API secrets in prompts, traces, or policy metadata.
[RC-AUDIT-07] A reviewer must be able to identify the policy clause cited by an agent.
[RC-AUDIT-08] Mark citations that do not exist in the index as invalid and remove them.
[RC-AUDIT-09] Keep deterministic simulator ground truth outside the decision pipeline.
[RC-AUDIT-10] Use the recorded rule verdict as the fallback for agent errors.
[RC-AUDIT-11] Do not treat a mock-provider result as a real model observation.
[RC-AUDIT-12] Keep policy documents versioned and assign stable clause identifiers.
[RC-AUDIT-13] Human review may override automation only through an auditable workflow.
[RC-AUDIT-14] Preserve generated message validation errors and fallback-used status.
[RC-AUDIT-15] Retain enough trace data to replay the recommendation and guard result.
