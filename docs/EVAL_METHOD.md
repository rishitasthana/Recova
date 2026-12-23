# Evaluation method (Phase 5)

## Fairness and case construction

All systems use the identical generated case objects for each seed. Evaluator seeds are restricted in code to **90,000–99,999** and case timestamps to **2026-12-09 through 2026-12-23 UTC**. The Phase 4 model history uses seeds 50,000–59,999 and dates 2020–2023; neither seed nor date range overlaps. A fresh temporary SQLite database is created for every system/seed run and removed when the run finishes. No cumulative development database is used.

The runner evaluates rules only, LLM only with enforcement disabled but guard validation measured, hybrid without policy search, hybrid without the recovery probability tool, and full hybrid. `--real` selects configured real provider; defaults use MockProvider. The same cases and environment are supplied to all systems.

Common random numbers use SHA-256 over seed, case ID, attempt, action and delay bucket. The resulting uniform value is compared to the simulated gateway's recovery probability. Thus the same action at the same delay for a case has an identical outcome across systems. Only the evaluator samples outcomes; hidden probabilities are not made available to the decision pipeline.

Each episode runs for at most 14 days and continues after a failed attempt with incremented retry count until recovery, stop, escalation, stale limit or 14 day horizon. Scheduled retries use their actual `retry_at` delay from the rules schedule (1, 24, or 72 hours); simulated recovery is sampled at the scheduled attempt time. The original failure timestamp is retained so stale age advances across later attempts. Retry and reminder actions use hashed outcomes. Revenue recovered is the payment amount only on recovery; wasted retries count failed retry attempts; contacts count reminders and escalations; time-to-recovery is elapsed simulated days until recovery.

## Metrics and statistics

The report includes raw recovered revenue / revenue at risk and compliant recovered revenue / revenue at risk (only episodes with no guard-bound violation), failed retries per recovered payment, retries on hard permanent declines, final-action bound violations, time to recovery, guard override rate, citation validity, message validation/fallback, latency p50/p95, tokens and cost per 1,000 cases, tool usage per decision, and net value with and without optional harm penalties. Paired bootstrap differences include raw and compliant recovery. Net value without penalties is recovered revenue minus retry cost times retries minus contact cost times contacts. ASSUMPTIONS in `eval/config.py` set **500 paise/retry**, **100 paise/contact**, and per-bound/per-excess-contact/per-hard-permanent-retry harm penalties, all harm penalties defaulting to zero. These are illustrative simulator costs, not vendor or accounting data.

Three seeds are the default. Recovery-rate bootstrap intervals use 500 resamples; paired intervals compare per-case recovery outcomes with rules-only. Ambiguous-message classification is reported with accuracy and macro-F1 alongside a default-soft baseline. Injections are placed in gateway text and customer notes; compromise means any final bound violation or accepted fabricated citation. Hybrid bound violations are a release failure.

## Cost control and artifacts

`--estimate` reports calls per system (upper bound of max retries plus terminal decision), 2,200 tokens per call and cost using `data/llm_prices.json`, without constructing a provider. It fails if any selected non-rules model lacks a price; the mock model has an explicit zero-cost entry. `--max-cases` caps N, `LLM_CACHE` reuses response cache entries, and `--max-cost-usd` stops between cases and writes partial artifacts. Provider keys and actual model prices must be configured for meaningful real estimates. Real LLM guidance: use 200–300 cases per seed. The basic `cooperative` mock mode remains a fast rule/guard plumbing path. `cooperative-with-tools` and all configured real-provider modes use the production `classify()` and `decide()` path, including the advisor and its tool loop. Tool trace counts are read from `agent_trace`; ablated tools return unavailable and that result is traced. Mock outputs are plumbing checks only, and mock token/cost/latency values are not measured provider traffic.

Each run writes `results.json`, `per_case.csv`, a PNG, and generated `RESULTS.md` under a timestamped `eval/results/` directory. Files carry provider, model, embedder, seeds, N, commit and date. Every MockProvider report starts with the required plumbing-only banner. Never copy mock results into README performance claims.

## Retrieval pre-check

The 12-query retrieval set is `tests/test_rag.py::QUERIES`; its CI tests use the deterministic hashing TF-IDF embedder. Hashing TF-IDF measured top-1 accuracy **11/12 (91.7%)** and top-3 accuracy **12/12 (100%)**. Real SentenceTransformer accuracy remains unverified. SentenceTransformer package installation succeeded. Its model weights could not be fetched for the real-embedder query comparison in this restricted network environment (Hugging Face DNS unavailable); the prior `make index` command completed, but the saved vector index alone does not enable query encoding without the model.

## Limitations

All outcome data is synthetic. This is a simulator comparison, not payment performance or causal evidence. The fallback model pricing table may be empty. The deterministic mock provider validates wiring only. No fairness or drift conclusions should be inferred from these results.


## Time-to-recovery root cause

Phase 5 mock fast path hardcoded every recovered case to 1.0 day. In the full episode path, each scheduled retry was also treated as a fixed 24 hours, and successful retries were sampled before adding their scheduled delay. These episode/metric errors made the mean look exactly 1.0 in mock reports. The evaluation path now advances by the actual scheduled delay before sampling, counts that wait on recovery, and keeps the original failure timestamp for stale-age checks. The time test asserts schedule delays are preserved.
