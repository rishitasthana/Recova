# ReCova - Hybrid LLM + Rules Payment Recovery Agent

ReCova is an offline-first payment recovery project. The current executable pipeline classifies generic decline codes, applies deterministic rules, simulates gateway actions, and records an SQLite audit trail. `MockProvider` is deterministic scaffolding and is **not a real LLM**. Agent, retrieval, model training, and comparative evaluation work is in progress; no performance results are claimed.

## Architecture

```mermaid
flowchart LR
  W[Generic event ingestion] --> C[Decline classification]
  C --> R[Deterministic safety rules]
  R --> G[Offline simulated gateway]
  G --> A[(SQLite audit trail)]
  A --> D[Streamlit dashboard]
```

## Key Design Decisions

- **LLM proposes, rules dispose.** Deterministic policy bounds must remain authoritative when the agent layer is completed.
- Unknown decline codes default to soft, and hard permanent codes are defined deterministically.
- Event IDs are unique and subscription IDs are required at intake.
- Simulator behavior and generated data should be seeded for reproducibility.

## Run locally

```powershell
python -m pip install -r requirements.txt
python scripts/generate_sim_data.py --n 100 --seed 7
python scripts/batch_runner.py
uvicorn api.main:app --reload
streamlit run dashboard/app.py
```

No payment gateway credentials are needed. An optional `WEBHOOK_SECRET` enables HMAC-SHA256 request verification.

## Evaluation results

No validated evaluation output is available yet. Run the evaluation harness after implementation; this section will be populated only from generated results.

## What Broke

The first simulator migration exposed assumptions in the old code that every event had a provider-specific identifier and that retries could create provider orders. Those assumptions were replaced with a generic unique event ID and an offline gateway adapter. Full migration verification is pending.

## Limitations

The simulator uses synthetic data and simplified assumptions. The mock provider is not a real LLM. The probability model and evaluation harness are not yet implemented, so no recovery or model performance claims are made.
