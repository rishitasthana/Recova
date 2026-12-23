# ReCova - Hybrid LLM + Rules Payment Recovery Agent

ReCova is an offline-first payment recovery project. Its pipeline classifies generic decline codes, applies deterministic policy bounds, can request an LLM intervention proposal, simulates gateway actions, and records an SQLite audit trail. Retrieval, model training, and comparative evaluation work remain for later phases; no performance results are claimed.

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

- **LLM proposes, rules dispose.** Deterministic rules and the policy guard remain authoritative.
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

## LLM configuration

`DECISION_MODE=rules` is the default and keeps the deterministic pipeline. Set `DECISION_MODE=llm` or `hybrid` to enable tier 3 classification and the intervention advisor, still subject to the deterministic guard. `LLM_PROVIDER` accepts `mock`, `openai-compatible`, or `anthropic`; set `LLM_MODEL` and the provider key as needed. `LLM_BASE_URL` supports OpenAI-compatible local servers. `MOCK_LLM_MODE=cooperative|adversarial` selects deterministic test proposals. Mock-provider runs are **not real LLM results**. Responses are cached under `data/llm_cache` by default; set `LLM_CACHE=false` to disable the cache.

## Evaluation results

No validated evaluation output is available yet. Run the evaluation harness after implementation; this section will be populated only from generated results.

## What Broke

The first simulator migration exposed assumptions in the old code that every event had a provider-specific identifier and that retries could create provider orders. Those assumptions were replaced with a generic unique event ID and an offline gateway adapter. Full migration verification is pending.

## Limitations

The simulator uses synthetic data and simplified assumptions. The mock provider is not a real LLM. The probability model and evaluation harness are not yet implemented, so no recovery or model performance claims are made.
## Policy library and retrieval

The synthetic policy library uses stable clause IDs. Run `make index` to build its local NumPy cosine index; `EMBEDDER=hashing-tfidf` is deterministic and offline. To use MiniLM locally, install `requirements-rag.txt` and set `EMBEDDER=sentence-transformer`. The API search route is `GET /policy/search?q=...&k=...`. The index files stay under ignored `data/index/`.

Use `make llm-smoke` only when a provider API key and model are configured. It makes live calls; provider-free test and batch runs use the deterministic mock, which is not a real LLM.
