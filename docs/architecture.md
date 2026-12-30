# Architecture and operational design

```mermaid
flowchart LR
  A[UCI source CSV] --> B[Schema validation]
  B --> C[SQLite and EDA]
  B --> D[Group-aware split]
  D --> E[Training CV and OOF threshold]
  E --> F[Versioned model bundle]
  E --> G[Held-out evaluation and SHAP]
  C --> H[Streamlit analytics]
  G --> H
  F --> I[Inference service]
  J[Compatible CSV or JSON] --> I
  I --> K[Scores and review flags]
  J --> L[Unlabeled PSI monitoring]
  C --> M[Evidence catalog]
  G --> M
  M --> N[Fact retrieval]
  O[Optional local LLM routing] --> N
  N --> H
```

Training and serving share an input contract and feature-transform pipeline. Training selection is based on grouped CV; the model bundle, out-of-fold predictions, evaluation, and importance files are persisted. API paths /v1/score and /v1/batch accept a strict Pydantic schema; /health identifies the loaded model. The Streamlit batch workflow validates UTF-8 CSV structure, size, row count, and feature values before scoring, emits a sequential record_number, and discards arbitrary additional columns. Drift monitoring compares feature distributions to the training partition using smoothed histogram PSI. It does not use new outcome labels or retrain.

The insight assistant's deterministic retrieval is always available. Optional Ollama routes questions to a closed set of fact IDs using structured JSON. The application validates the IDs and renders only stored factual text; no LLM-generated metrics are shown. Unsupported questions abstain. No uploaded rows go to the LLM. Optional model inference has been exercised with a mocked HTTP transport, not a live Ollama server.

Local development runs without paid APIs. Docker configuration and GitHub Actions are supplied for testing in their respective environments. Public hosting requires additional security and operational work.
