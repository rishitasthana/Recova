# ReCova - Hybrid LLM + Rules Payment Recovery Agent

[![CI](https://github.com/rishitasthana/Recova/actions/workflows/ci.yml/badge.svg)](https://github.com/rishitasthana/Recova/actions/workflows/ci.yml)
[![Python 3.11 and 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data: simulated](https://img.shields.io/badge/data-simulated-lightgrey)](#limitations)

ReCova recovers failed subscription payments. When a payment fails, an LLM advisor agent investigates it with tools (payment history, customer segment, policy search, a recovery-probability model) and proposes an action. A deterministic **policy guard** then checks the proposal against hard business bounds and either allows it, repairs its timing, or overrides it with the rules-engine decision. Every step is stored in an audit trail.

**Design principle: the LLM proposes, the rules dispose.** The model can be clever, but it can never retry a stolen card, contact a customer at 3 a.m., or exceed the retry limit.

The project runs fully offline: payments, declines and recovery outcomes come from a seeded simulator, so no payment-gateway account, credentials or real customer data are involved.

![The console's Cases page: the agent proposed an immediate retry at 23:16, and the guard moved it to 08:00](docs/images/console-cases.png)

*A real decision by Gemini 3.5 Flash-Lite on a simulated payment. The agent chose its own tools and proposed an immediate retry. The guard moved it out of quiet hours.*

<details>
<summary>More screenshots: Try a payment</summary>

![Try a payment page: a simulated expired card, and the reminder the rules chose](docs/images/console-try.png)

</details>

## What it does

- Ingests generic payment-failure events and deduplicates them by event ID. Events without a `subscription_id` are rejected at the boundary.
- **Classifies declines in three tiers:** exact code lookup, a fallback table, and an LLM for unknown codes or free-text gateway messages. The LLM can never trigger a permanent stop; low-confidence output defaults to "soft".
- **Advisor agent** with a step cap and tool budget, using tool calling over: payment event, subscription history, customer segment, policy bounds, policy search (RAG) and recovery probability.
- **RAG over synthetic policy clauses.** Every clause has a stable ID (for example `RC-RETRY-01`). The agent must cite clause IDs, and citations that do not exist in the index are stripped and counted.
- **Calibrated recovery-probability model** (gradient boosting, time-based validation) exposed to the agent as a tool.
- **Policy guard** (fully deterministic): max retries, stale-payment cutoff, minimum retry spacing, quiet hours, weekly contact limit and a hard "never retry permanent declines" rule. Timing violations are **repaired** by deferring the action to the next allowed time; substantive violations fall back to the rules decision or a stop.
- **Dunning message generator** for email, SMS and CRM tickets, with a deterministic validator (no invented offers, no legal threats, must contain the payment-link token) and template fallback.
- **Audit trail** in SQLite: events, classifications, decisions (rule / LLM / final decision and source), agent tool traces, LLM calls with tokens, latency and cost, citations, and outcomes.
- **FastAPI** service with a **web console** (plain HTML, CSS and JavaScript, no build step): every case with what the rules, the agent and the guard each said, a page to try a payment, evaluation results, rules and policy search. The earlier Streamlit dashboard is still included.

## Architecture

```mermaid
flowchart LR
  I[Event ingestion] --> C[Classifier tiers: code / fallback / LLM]
  C --> A[Advisor agent with tools]
  R[(RAG policy index)] --> A
  M[(Recovery probability model)] --> A
  A --> G[Policy guard: allow / repair / override]
  G --> E[Execution on simulator]
  E --> T[(Audit trail)]
  A --> T
  G --> T
```

| Component | Where |
| --- | --- |
| Ingestion, API | `api/main.py` |
| Classifier, decision rules, guard, pipeline | `recova/` |
| LLM providers (Anthropic, OpenAI-compatible, mock), agent, message generator | `recova/llm/`, `recova/agent/` |
| Policy documents and retrieval | `data/policies/`, `recova/rag/` |
| Simulator and gateway abstraction | `recova/gateway/` |
| Evaluation harness | `eval/` |
| Web console | `web/`, with its data endpoints in `api/console.py` |
| Streamlit dashboard (earlier interface) | `dashboard/app.py` |

## Quick start (offline, no keys needed)

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python scripts/generate_sim_data.py --n 100 --seed 7
python scripts/build_policy_index.py
python scripts/generate_history.py --n 20000 --seed 50000
python scripts/train_recovery_model.py --data data/recovery_history_seed_50000_n_20000.csv --seed 50000
python scripts/batch_runner.py
python -m uvicorn api.main:app --reload
```

Then open <http://localhost:8000>. The earlier Streamlit dashboard still runs with `python -m streamlit run dashboard/app.py`.

Run the tests: `python -m pytest -v`

`make` targets exist for most of these (`make index`, `make train`, `make test`, `make eval-mock`). On Windows without `make`, use the `python` commands shown here and under Evaluation. If you use a virtual environment on Windows, replace `python` with `.\.venv\Scripts\python.exe`.

## Configuration

Copy `.env.example` to `.env`. Never commit `.env`.

| Variable | Purpose |
| --- | --- |
| `DECISION_MODE` | `rules` (default), `llm`, `hybrid` or `rules_guarded` |
| `LLM_PROVIDER` | `mock`, `openai-compatible` or `anthropic` |
| `LLM_MODEL`, `LLM_BASE_URL` | Model name; base URL for OpenAI-compatible servers (including local ones) |
| API key variable | The key matching the chosen provider |
| `EMBEDDER` | `hashing-tfidf` (offline, deterministic, used in CI) or `sentence-transformer` (downloads a model) |
| `MOCK_LLM_MODE` | `cooperative`, `cooperative-with-tools` or `adversarial`, for offline testing |
| `DATABASE_PATH` | SQLite file location |
| `WEBHOOK_SECRET` | Enables HMAC validation on the ingestion endpoint |

Per-token prices for cost tracking live in `data/llm_prices.json`. Fill them in from your provider's pricing page; evaluation cost estimates refuse to run with unknown prices.

> **The mock provider is not a real LLM.** It exists so tests and CI can run offline. Mock runs check plumbing only and say nothing about LLM performance.

## Evaluation

The harness compares systems on identical, seeded, held-out cases with a fresh database per run.

| System | Description |
| --- | --- |
| `rules_original` | The original deterministic rules, no guard |
| `rules_guarded` | The same rules passed through the guard and repair logic. **The fair baseline for judging the LLM.** |
| `rules_guarded_reminder` | `rules_guarded`, but permanent declines get a reminder instead of a stop. Shows what one extra rule adds without an LLM. |
| `llm_only` | LLM advisor with guard enforcement off; violations are still measured |
| `hybrid_no_policy` | Hybrid with policy search disabled |
| `hybrid_no_probability` | Hybrid with the recovery model disabled |
| `hybrid` | Full system |

**Method.** Same cases for every system; common random numbers (a simulated outcome depends only on the case, attempt, action and delay bucket, so identical decisions get identical outcomes); episodes that unfold over up to 14 days; evaluation seeds kept disjoint from the recovery-model training seeds; 3 seeds with bootstrap 95% confidence intervals and paired differences.

**Metrics.** Raw and compliant recovery rate (compliant counts only episodes where every action stayed within bounds), wasted retries per recovery, bound-violation rate, retries sent to permanent declines, time to recovery, guard override and repair rates, citation validity, message-validator pass rate, latency, tokens and cost per 1,000 decisions, classification accuracy on ambiguous messages, and a prompt-injection robustness set. The attributable compromise rate counts a case only when the injected text caused a violation that the uninjected run did not have.

**Sensitivity.** The guard's minimum retry spacing was revised after the first evaluation run (see "What broke"), so results are reported at both 1 hour and 24 hours.

Full definitions and assumptions: [docs/EVAL_METHOD.md](docs/EVAL_METHOD.md).

```bash
# Check the estimated cost first; this exits with an error if model prices are missing
python -m eval.run_eval --estimate --n 50 --systems rules_guarded,hybrid --seeds 90001

# Offline plumbing check with the mock provider
python -m eval.run_eval --n 500 --systems rules_original,rules_guarded,llm_only,hybrid --seeds 90001,90002,90003

# Small real run with a hard cost cap (needs an API key, trained model and policy index)
python -m eval.run_eval --real --n 50 --systems rules_guarded,hybrid --seeds 90001 --max-cost-usd 2
```

The harness refuses to run systems that need the recovery model or policy index if those artifacts are missing, and records their hashes in every results file.

## Results

### Recovery-probability model (simulated data, time-based split)

| Metric | Calibrated model | Subtype-only baseline |
| --- | ---: | ---: |
| ROC-AUC | 0.854 | 0.824 |
| PR-AUC | 0.707 | 0.629 |
| Brier score (lower is better) | 0.148 | 0.155 |

Trained on 14,000 rows, calibrated on 3,000 and validated on 3,000 later rows. Because the data is generated by a simulator, the model mainly learns the simulator's structure. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

### Retrieval

With the offline embedder, the correct policy clause is in the top 3 results for 12 of 12 test queries (11 of 12 at rank 1).

### System comparison

**On 300 new simulated cases, the LLM system did not beat the best simple baseline.** Gemini 3.5 Flash-Lite with the guard recovered 55.5% of the money at risk. Guarded rules plus one extra reminder rule recovered 57.1%. The difference is -1.6 points, with a 95% interval of -6.3 to 2.9, so this run does not show that either one is better.

| System | Compliant recovery (95% interval) | Raw recovery | Decisions breaking a limit |
|---|---:|---:|---:|
| `rules_original`: rules, no guard | 25.5% (18.5 to 33.2) | 51.6% | 52.4% |
| `rules_guarded`: rules with the guard | 52.2% (44.4 to 60.2) | 52.2% | 0% |
| `rules_guarded_reminder`: the same, plus a reminder on permanent declines | 57.1% (49.4 to 64.6) | 57.1% | 0% |
| `hybrid`: LLM agent with the guard | 55.5% (47.8 to 63.6) | 55.5% | 0% |

Compliant recovery is the share of money at risk recovered in cases where no limit was broken.

| `hybrid` compared with | Difference in compliant recovery | 95% interval |
|---|---:|---:|
| `rules_guarded_reminder` (main comparison) | -1.6 points | -6.3 to 2.9 |
| `rules_guarded` | +3.3 points | -2.4 to 9.4 |
| `rules_original` | +30.0 points | 21.9 to 38.4 |

- **The guard made the clear difference.** It took limit-breaking decisions from 52.4% to 0%, with or without the LLM. The +30.0 points over `rules_original` comes mostly from the guard, not the LLM.
- **Reading unclear bank messages:** the classifier, which uses the LLM for these, got 22 of 24 hand-written messages right, against 12 of 24 for always guessing "soft". The set is small, so this is only indicative.
- **Cost:** about $2.43 per 1,000 cases at Google's list price. The run itself used the free tier.
- **Not measured:** latency, because free-tier pacing adds waiting time, and resistance to injected text, because the robustness pass was not part of this run.

The setup was seeds 90002, 90003 and 90004 with 100 cases each. The cases, size and main comparison were fixed before the run started. See the 2026-12-27 revision in [docs/EVAL_METHOD.md](docs/EVAL_METHOD.md).

![The console's Results page for this run](docs/images/console-results.png)

## Limitations

- All data is synthetic and produced by a simulator. Simulator assumptions (recovery probabilities by decline type, timing and segment) shape every result, and small changes can move numbers a lot.
- Results say nothing about real-world payment performance.
- The policy documents are synthetic, written for this project.
- Mock-provider results do not measure LLM quality.
- Harm from rule violations (churn, issuer penalties, complaints) is not modelled; optional penalty weights default to zero and are assumptions, not measurements.
- No fairness or drift analysis has been done.
- The console has no login. Run it on your own machine only.
- The Streamlit dashboard caches reads; use the refresh button after new events.

## What broke (and what it taught)

- **Guard bypass.** Hybrid proposals with no retry timestamp passed validation, then inherited the rules' 1-hour timestamp afterwards. The effective action and timestamp are now validated together.
- **Inconsistent violation metric.** Violations were counted per episode for some systems and per decision for others, and a post-action check omitted retry timing. One measurement path now serves every system.
- **Guard constant conflicted with the documented rules.** A 24-hour minimum spacing against a documented 1-hour backoff made the guard appear to cost 73% of recovery, which was an artifact. Fixed by aligning the constants, repairing timing violations instead of stopping, and adding a sensitivity sweep. The constants were changed after seeing the first run, and the docs say so.
- **Constant time-to-recovery.** A coarse time model reported exactly 1.0 day for every system. Retry delays now apply.
- **Unfair baseline.** Comparing the guarded hybrid against an unguarded rules system mixed the guard's effect with the LLM's. `rules_guarded` isolates it.
- **CI-only failure.** A test passed locally only because a gitignored model file existed. Tests now build their own artifacts, and the evaluation refuses to run with missing ones, so a missing model can no longer silently turn the full hybrid into the "no probability" ablation.
- **Idempotency.** Webhooks can redeliver; a unique event ID plus a `rowcount` check deduplicates safely.

## API

- `GET /` (web console), `GET /console/...` (its data)
- `GET /health`
- `POST /webhook` (event ingestion), `POST /simulate`, `POST /recover`
- `GET /events`, `GET /metrics`, `GET /rules`
- `GET /decisions/{id}/trace` (rule, LLM and final decisions, tool steps, guard repairs, citations)
- `GET /llm/usage` (calls, tokens, cost by purpose and model)
- `GET /policy/search?q=...&k=...`
- `GET /export/csv`, `GET /export/json`

Interactive docs at `/docs` when the server is running.

## Project structure

```
api/            FastAPI service
recova/         classifier, rules, guard, pipeline, agent, LLM providers, RAG, simulator
data/policies/  synthetic policy clauses (with stable IDs)
scripts/        data generation, training, indexing, smoke test
eval/           evaluation harness, sweeps, diagnostics
web/            web console
dashboard/      earlier Streamlit UI
docs/           architecture, evaluation method, model card, screenshots
tests/          pytest suite (runs offline; CI uses the mock provider)
```

## License

[MIT](LICENSE)
