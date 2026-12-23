# Architecture

```mermaid
flowchart LR
  E[Payment event] --> C[Classification]
  C --> R[Deterministic rules]
  R --> A[Simulated gateway action]
  A --> D[(SQLite audit chain)]
```

The current pipeline is deterministic and offline. The LLM and retrieval layers remain under development.
