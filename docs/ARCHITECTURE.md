# Architecture

ReCova takes a failed payment, decides what to do about it, and records why. The LLM proposes an action; deterministic code has the final say. Payments and outcomes come from an offline simulator.

```mermaid
flowchart TD
  E[Failed payment event] --> C{Classifier}
  C -->|known code| K[Lookup tables]
  C -->|unknown code or free text| L[LLM classifier]
  K --> R[Rules engine: fallback decision]
  L --> R
  R -->|DECISION_MODE=rules| X[Execution on the simulator]
  R -->|llm or hybrid| A[Advisor agent]
  T1[Payment, history, segment] --> A
  T2[Policy search] --> A
  T3[Recovery probability model] --> A
  T4[Policy bounds] --> A
  A --> G{Policy guard}
  G -->|allowed| X
  G -->|bad timing: moved to the next allowed time| X
  G -->|not allowed: rules decision or stop| X
  X --> D[(SQLite audit trail)]
  A --> D
  G --> D
```

## Steps

1. **Ingestion** (`api/main.py`): stores the event. A unique event ID removes duplicates.
2. **Classification** (`recova/classifier.py`): marks the decline hard or soft from lookup tables. Unknown codes and free text go to the LLM. A low-confidence answer becomes soft, and the LLM can never trigger a permanent stop.
3. **Rules** (`recova/decision_engine.py`): six ordered rules, first match wins. This is the decision in `rules` mode and the fallback in the other modes.
4. **Advisor agent** (`recova/agent/`): a real model chooses its own tool calls within a step limit, then returns an action, a reason and the policy clauses it relied on. The mock provider follows a script instead.
5. **Policy guard** (`recova/guard.py`): checks retry limits, payment age, retry spacing, quiet hours, weekly contacts and codes that must never be retried. Bad timing is moved to the next allowed time. Anything else that breaks a limit falls back to the rules decision, or to a stop. Citations that do not exist are removed and counted.
6. **Execution** (`recova/execution.py`): runs retries on the simulated gateway and writes messages and tickets to the log. Nothing is sent.
7. **Audit trail** (`recova/db.py`): events, classifications, rule, LLM and final decisions, tool calls, LLM usage, and outcomes.

## Decision modes

| `DECISION_MODE` | Who proposes | Guard |
| --- | --- | --- |
| `rules` (default) | Rules engine | Not applied |
| `rules_guarded` | Rules engine | Applied |
| `llm`, `hybrid` | Advisor agent | Applied |

If the LLM cannot be reached, the rules decision is used and the failure is recorded.

## Supporting parts

- **LLM providers** (`recova/llm/`): Anthropic, any OpenAI-compatible API, and an offline mock. They validate structured output, cache responses, record tokens and cost, and stop safely when a rate or daily limit runs out.
- **Policy search** (`recova/rag/`): finds clauses in `data/policies/`. Each clause has a stable ID.
- **Recovery model** (`recova/recovery_model.py`): see [MODEL_CARD.md](MODEL_CARD.md).
- **Evaluation** (`eval/`): compares systems on the same simulated cases. In the `llm_only` system the guard measures but does not block. See [EVAL_METHOD.md](EVAL_METHOD.md).
- **Web console** (`web/`, `api/console.py`): served by the API at `/`. Groups every attempt on a payment into one case and shows the audit trail, saved evaluation results, rules and policy search.
- **Streamlit dashboard** (`dashboard/app.py`): the earlier interface, reading the same data.
