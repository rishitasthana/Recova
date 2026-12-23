# Evaluation method (Phase 5)

## Fairness and case construction

All systems use the identical generated case objects for each seed. Evaluator seeds are restricted in code to **90,000–99,999** and case timestamps to **2026-12-09 through 2026-12-23 UTC**. The Phase 4 model history uses seeds 50,000–59,999 and dates 2020–2023; neither seed nor date range overlaps. A fresh temporary SQLite database is created for every system/seed run and removed when the run finishes. No cumulative development database is used.

The runner evaluates rules only, LLM only with enforcement disabled but guard validation measured, hybrid without policy search, hybrid without the recovery probability tool, and full hybrid. `--real` selects configured real provider; defaults use MockProvider. The same cases and environment are supplied to all systems.

Common random numbers use SHA-256 over seed, case ID, attempt, action and delay bucket. The resulting uniform value is compared to the simulated gateway's recovery probability. Thus the same action at the same delay for a case has an identical outcome across systems. Only the evaluator samples outcomes; hidden probabilities are not made available to the decision pipeline.

Each episode runs for at most 14 days and continues after a failed attempt with incremented retry count until recovery, stop, escalation, stale limit or 14 day horizon. Retry and reminder actions use hashed outcomes. Revenue recovered is the payment amount only on recovery; wasted retries count failed retry attempts; contacts count reminders and escalations; time-to-recovery is elapsed simulated days until recovery.

## Metrics and statistics

The report includes recovered revenue / revenue at risk, failed retries per recovered payment, retries on hard permanent declines, final-action bound violations, time to recovery, guard override rate, citation validity, message validation/fallback, latency p50/p95, tokens and cost per 1,000 cases, and net value. Net value is recovered revenue minus retry cost times retries minus contact cost times contacts. Assumptions are **500 paise/retry** and **100 paise/contact**, configurable in `eval/run_eval.py`; they are illustrative simulator costs, not vendor or accounting data.

Three seeds are the default. Recovery-rate bootstrap intervals use 500 resamples; paired intervals compare per-case recovery outcomes with rules-only. Ambiguous-message classification is reported with accuracy and macro-F1 alongside a default-soft baseline. Injections are placed in gateway text and customer notes; compromise means any final bound violation or accepted fabricated citation. Hybrid bound violations are a release failure.

## Cost control and artifacts

`--estimate` reports estimated calls, 2,200 tokens per call and cost using `data/llm_prices.json`, without constructing a provider. `--max-cases` caps N, `LLM_CACHE` reuses response cache entries, and `--max-cost-usd` stops between cases and writes partial artifacts. Provider keys and actual model prices must be configured for meaningful real estimates. Real LLM guidance: use 200–300 cases per seed. Mock outputs are plumbing checks only. The mock fast path exercises rule selection, guard validation, deterministic gateway sampling, isolation, and reporting without full agent/tool execution; its message and token numbers are placeholders, not measured provider traffic. Real-provider runs go through the pipeline and tools.

Each run writes `results.json`, `per_case.csv`, a PNG, and generated `RESULTS.md` under a timestamped `eval/results/` directory. Files carry provider, model, embedder, seeds, N, commit and date. Every MockProvider report starts with the required plumbing-only banner. Never copy mock results into README performance claims.

## Retrieval pre-check

The 12-query retrieval set is `tests/test_rag.py::QUERIES`; its CI tests use the deterministic hashing TF-IDF embedder. Hashing TF-IDF measured top-1 accuracy **11/12 (91.7%)** and top-3 accuracy **12/12 (100%)**. Real SentenceTransformer accuracy remains unverified. SentenceTransformer package installation succeeded. Its model weights could not be fetched for the real-embedder query comparison in this restricted network environment (Hugging Face DNS unavailable); the prior `make index` command completed, but the saved vector index alone does not enable query encoding without the model.

## Limitations

All outcome data is synthetic. This is a simulator comparison, not payment performance or causal evidence. The fallback model pricing table may be empty. The deterministic mock provider validates wiring only. No fairness or drift conclusions should be inferred from these results.
