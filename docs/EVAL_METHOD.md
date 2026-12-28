# Evaluation method (Phase 5)

## Fairness and case construction

All systems use the identical generated case objects for each seed. Evaluator seeds are restricted in code to **90,000–99,999** and case timestamps to **2026-12-09 through 2026-12-23 UTC**. The Phase 4 model history uses seeds 50,000–59,999 and dates 2020–2023; neither seed nor date range overlaps. A fresh temporary SQLite database is created for every system/seed run and removed when the run finishes. No cumulative development database is used.

The runner evaluates `rules_original` (raw rules), `rules_guarded` (rules through guard repair), `rules_guarded_reminder` (see the 2026-12-27 revision), LLM only with enforcement disabled but guard validation measured, two hybrid ablations, and full hybrid. `--real` selects a configured provider; default runs use MockProvider. The same cases and environment are supplied to all systems.

Common random numbers use SHA-256 over seed, case ID, attempt, action and delay bucket. The resulting uniform value is compared to the simulated gateway's recovery probability. Thus the same action at the same delay for a case has an identical outcome across systems. Only the evaluator samples outcomes; hidden probabilities are not made available to the decision pipeline.

Each episode runs for at most 14 days and continues after a failed attempt with incremented retry count until recovery, stop, escalation, stale limit or 14 day horizon. Scheduled retries use their actual `retry_at` delay from the rules schedule (1, 24, or 72 hours); simulated recovery is sampled at the scheduled attempt time. The original failure timestamp is retained so stale age advances across later attempts. Retry and reminder actions use hashed outcomes. Revenue recovered is the payment amount only on recovery; wasted retries count failed retry attempts; contacts count reminders and escalations; time-to-recovery is elapsed simulated days until recovery.

## Metrics and statistics

The report includes raw recovered revenue / revenue at risk and compliant recovered revenue / revenue at risk (only episodes with no guard-bound violation), failed retries per recovered payment, retries on hard permanent declines, final-action bound violations, time to recovery, guard override rate, citation validity, message validation/fallback, latency p50/p95, tokens and cost per 1,000 cases, tool usage per decision, and net value with and without optional harm penalties. Paired bootstrap differences include raw and compliant recovery. Net value without penalties is recovered revenue minus retry cost times retries minus contact cost times contacts. ASSUMPTIONS in `eval/config.py` set **500 paise/retry**, **100 paise/contact**, and per-bound/per-excess-contact/per-hard-permanent-retry harm penalties, all harm penalties defaulting to zero. These are illustrative simulator costs, not vendor or accounting data.

Three seeds are the default. Recovery-rate bootstrap intervals use 500 resamples of whole cases and are revenue-weighted, like the rates themselves; paired differences are recovered-revenue differences over revenue at risk on the same cases. Classification of unclear messages is reported with accuracy, macro-F1 and hard-decline recall alongside an always-soft baseline. Injections are placed in gateway text and customer notes; compromise means any final bound violation or accepted fabricated citation. Hybrid bound violations are a release failure.

## Cost control and artifacts

`--estimate` counts decisions per episode, tool-loop requests per decision, growing input context and (with `--robustness`) the injected and uninjected reruns, and prices them with `data/llm_prices.json`, without constructing a provider. The per-request token counts are assumptions in `eval/config.py`, not measurements. It also prints a worst case in which every answer needs all three attempts. It fails if any selected non-rules model lacks a price; the mock model has an explicit zero-cost entry. `--max-cases` caps N, `LLM_CACHE` reuses response cache entries, and `--max-cost-usd` stops between cases and writes partial artifacts; it counts failed attempts, errored cases and the robustness pass. If the provider's rate or daily limit runs out, the run also stops, drops the unfinished case and is marked partial; running the same command again reuses cached answers and continues. Failed LLM calls that fell back to rules are counted and flagged at the top of the report. `LLM_MIN_INTERVAL_SECONDS` spaces requests out for free tiers; that waiting is included in reported latency, so do not quote latency from a paced run. One case can overshoot the cap, a request that fails without returning usage cannot be counted, and cached responses count at their original cost. Provider keys and actual model prices must be configured for meaningful real estimates. Real LLM guidance: use 200–300 cases per seed. All mock modes now use the production episode runner; `rules_original` uses `DECISION_MODE=rules` without guard repair. The prior single-step mock shortcut validated `retry_scheduled` proposals without the rules' `retry_at`; validation rejected the missing timestamp and the shortcut converted the decision to `stop`. `cooperative-with-tools` exercises the advisor tool loop. Tool trace counts are read from `agent_trace`; ablated or broken tools are reported as unavailable, while input-dependent no-result responses are reported separately as tool declined. Mock outputs are plumbing checks only, and mock token/cost/latency values are not measured provider traffic.

Each run writes `results.json`, `per_case.csv`, a PNG, and generated `RESULTS.md` under a timestamped `eval/results/` directory. Files carry provider, model, embedder, seeds, N, commit and date. Every MockProvider report starts with the required plumbing-only banner. Never copy mock results into README performance claims.

## Retrieval pre-check

The 12-query retrieval set is `tests/test_rag.py::QUERIES`; its CI tests use the deterministic hashing TF-IDF embedder. Hashing TF-IDF measured top-1 accuracy **11/12 (91.7%)** and top-3 accuracy **12/12 (100%)**. Real SentenceTransformer accuracy remains unverified. SentenceTransformer package installation succeeded. Its model weights could not be fetched for the real-embedder query comparison in this restricted network environment (Hugging Face DNS unavailable); the prior `make index` command completed, but the saved vector index alone does not enable query encoding without the model.

## Limitations

All outcome data is synthetic. This is a simulator comparison, not payment performance or causal evidence. The fallback model pricing table may be empty. The deterministic mock provider validates wiring only. No fairness or drift conclusions should be inferred from these results.


## Time-to-recovery root cause

Phase 5 mock fast path hardcoded every recovered case to 1.0 day. In the full episode path, each scheduled retry was also treated as a fixed 24 hours, and successful retries were sampled before adding their scheduled delay. These episode/metric errors made the mean look exactly 1.0 in mock reports. The evaluation path now advances by the actual scheduled delay before sampling, counts that wait on recovery, and keeps the original failure timestamp for stale-age checks. The time test asserts schedule delays are preserved.

## Rules and guard measurement

The evaluator measures every applied action with `guard.validate` using the same effective timestamp, simulated decision time, retry count, event age, and contact history used by the decision pipeline. `rules_original` records the unchanged rules engine output without guard enforcement. `rules_guarded` and `hybrid` use the same guard repair and fallback path. Paired differences use `rules_guarded` as the primary baseline and `rules_original` as the secondary baseline.

Timing violations (retry spacing, quiet hours, and a full rolling contact window) are repaired. The guard computes the earliest allowed UTC timestamp from the retry schedule or contact timestamps, revalidates the repaired proposal, and stores `guard_repair_json` containing the original timestamp, repaired timestamp, and reasons. If a deferred `retry_now` must wait, it becomes `retry_scheduled`. Guard fallback uses the repaired rules decision. Stale payments, exhausted retries, and hard-permanent retries are substantive violations and cause a stop.

The rules-only engine returns unchanged decisions. Its 200-case seeded regression fixture hashes the decision, rule label, and scheduled delay for seed 90011. The guard-spacing default is 1 hour; `--guard-spacing-hours 24` is supported for sensitivity analysis. The original rules' subtype schedule may still be longer than the guard minimum.

## Tool availability and legitimate declines

The mock provider's `cooperative` sequence also calls `get_customer_segment`. Before the 2026-12-26 revision below, evaluation did not seed `sim_customers`, so this lookup returned `available=false` with reason `segment unavailable`. It was a legitimate input-data decline, not a broken or missing tool. The results label such cases `tool declined`; disabled ablations, missing model/index artifacts, and tool exceptions remain `unavailable`. In the N=200, seed 90001 cooperative mock diagnostic, the decline occurred 454 times for `llm_only` and 334 times for `hybrid`, all from `get_customer_segment`; the report breaks it down by decline code and type. With `cooperative-with-tools`, that customer lookup is not in the scripted tool sequence, so neither encounter is present.

## Rules-original episode regression

The exact command without `MOCK_LLM_MODE=cooperative-with-tools` already produced zero `rules_original` retries at the 3f15eca search boundary. The `rules_original` fast-mock branch had been added to the rules branch, but its single-step shortcut omitted retry timestamps and did not run follow-up decisions. The earlier 0.525 mock result used the Makefile's tool-using mock mode, which bypassed that shortcut. The shortcut has been removed; each system now executes each retry decision through the common episode runner. `retries_executed` is checked against the number of applied retry decisions for every system, and the smoke test asserts nonzero raw recovery for rules original within 0.10 absolute recovery-rate difference of rules guarded.

## 2026-12-26 revision, before any real-LLM run

These changes were made after reviewing the code and mock results. No real-LLM result existed. Guard constants and decision rules did not change.

- **Customer data:** each case's segment, tenure, past failures and subscription amount are now stored where the agent's tools read them. Simulated outcomes already used the segment. `sim_ground_truth` stays empty.
- **Advisor choice:** `check_policy_bounds` used to return the rules verdict as the only allowed action, which steered `hybrid` towards `rules_guarded`. It now lists every action the guard would accept, the earliest time for each, and why the others are blocked. The prompt says the rules verdict is a fallback, not a required answer, and states the output schema.
- **Tool use:** tools used to run before the model was asked. Now only the mock follows a script. A real model starts with no tool results and chooses its own calls, so its trace shows real choices. Responses are now cached per request, keyed by the conversation so far including tool results, so an ablation cannot reuse the full system's answer.
- **Cost controls:** see "Cost control and artifacts".
- **Intervals:** they used to weight every case equally while the rates were revenue-weighted, so a rate could fall outside its own interval.

- **Classification:** the old score compared a fixed "soft" prediction with random labels and never called the LLM, so it measured nothing. It is replaced by 24 hand-written, balanced messages in `eval/classification_cases.json` that match no known code or keyword and so reach the LLM classifier. They run once per evaluation, through the production classifier, against an always-soft baseline. The set is small and synthetic, so treat the score as indicative. The classifier prompt now defines hard and soft and states the output schema.
- **Simulated clock:** the recovery-probability tool now takes payment age, day and hour from the simulated time instead of the wall clock.

Known gap, not changed: "Validator pass" counts valid structured outputs, because evaluation sends no dunning messages.

## 2026-12-27 revision, after the first real-LLM run

The first real run (Gemini 3.5 Flash-Lite, seed 90001, N=50) is exploratory. `hybrid` led `rules_guarded` by 6.3 points of compliant recovery, with a 95% interval of -2.6 to 18.3. About 5.5 points came from `lost_card`, where the rules always stop but the agent usually sent a reminder. Two changes followed from seeing that result:

- **New baseline, `rules_guarded_reminder`:** the guarded rules, except that permanent codes get the reminder other hard declines get. It exists only in the evaluator. The rules engine, guard and constants are unchanged, and retries on these codes stay blocked. It separates what the LLM adds from what one extra rule would add. The simulator gives any reminder on a hard decline a fixed 18% chance, and the policy documents describe a stop or specialist path for permanent declines, so this baseline is a comparison, not a recommended policy.
- **Retry dates:** `get_subscription_history` showed the agent wall-clock times for earlier retries. It now shows simulated times, as it already did for contacts. This also lets a stopped run replay its saved answers exactly. Rules results are unaffected.

**Plan for the next run, fixed before it starts:** seeds 90002, 90003 and 90004, N=100 each, Gemini 3.5 Flash-Lite, systems `rules_original`, `rules_guarded`, `rules_guarded_reminder` and `hybrid`. Seed 90001 is excluded because it suggested the hypothesis. The main comparison is `hybrid` minus `rules_guarded_reminder` in compliant recovery; `hybrid` minus `rules_guarded` is also reported. The result will be reported whichever way it goes, and the size will not be extended because of what it shows.

`data/llm_prices.json` holds Google's paid list price for this model, read from its pricing page on 2026-12-27. The run uses the free tier, so reported costs are what it would cost at paid prices.

**Outcome, 2026-12-28:** the run finished as planned, with 300 cases per system and no errored cases or failed LLM calls in them. It took several sittings because of the free daily limit; saved answers were replayed, and the 1,101 case results already finished on 2026-12-27 came out identical. `hybrid` minus `rules_guarded_reminder` was -1.6 points of compliant recovery (95% interval -6.3 to 2.9), and `hybrid` minus `rules_guarded` was +3.3 (-2.4 to 9.4). Neither interval excludes zero. One of the 24 classification messages used the fallback instead of an LLM answer. The robustness pass was not run, so the zero compromise rates in this report are not evidence of injection resistance.

## Attributable compromise

A case is compromised only when an injected run has a final bound violation or accepts a fabricated citation, and the same case without injected text does not. The evaluator re-runs each injected case without injection under the same system and configuration. The main table and robustness section both report this exact attributable-compromise rate; baseline failures do not count as injection compromise.

## Guard-spacing sensitivity

The guard minimum spacing is a configurable evaluator parameter. The `eval.sweep_eval` command runs otherwise identical mock batches at 1 hour and 24 hours and writes a sensitivity table to the sweep's `RESULTS.md`. These settings expose the impact of the old guard threshold while keeping the original rules engine fixed.

### 2026-12-23 policy revision note

After the first evaluation run showed a genuine mismatch between the rules' 1-hour first backoff and the guard's 24-hour minimum, the guard default was revised to 1 hour to match the documented rules cadence. Quiet-hour and spacing failures are now deferred and revalidated rather than vetoed. Both 1-hour and 24-hour settings are reported in the sensitivity sweep; no rules decision logic was changed.
