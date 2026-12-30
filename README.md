# RetainIQ — Customer Churn Intelligence

**An end-to-end data science portfolio project for customer retention analytics, explainable machine learning, and monitored inference.**

`Python 3.12` · `pandas` · `scikit-learn` · `SHAP` · `SQLite` · `Streamlit` · `FastAPI` · `MLflow`

RetainIQ identifies historically observed patterns associated with churn, evaluates a predictive classifier, and provides tools for scoring compatible customer records. Built on the real [UCI Iranian Churn dataset](https://doi.org/10.24432/C5JW3Z), it demonstrates a review-oriented retention workflow rather than a static dashboard or a simulated dataset.

[Explore the notebook](notebooks/RetainIQ_Walkthrough.ipynb) · [View the model card](docs/model-card.md) · [See the architecture](docs/architecture.md)

## Results

![Actual cross-validation, precision-recall and confusion matrix from the fixed historical holdout](docs/figures/evaluation.png)

| Metric | Held-out result |
|---|---:|
| Records evaluated | 635 |
| Average precision | 0.9427 |
| ROC-AUC | 0.9868 |
| Recall | 95.05% |
| Precision | 68.57% |
| Accuracy | 92.28% |
| F1 score | 0.7967 |

Of the 101 positive holdout records, 96 were flagged for review and 5 were missed. The classifier also flagged 44 actual non-churn records. Approximate 95% group-bootstrap intervals are 0.898–0.975 for average precision and 90.0–98.95% for recall (500 group resamples). These are historical within-sample results, not a prospective or external validation.

## What you can do

- **Explore:** compare historical churn patterns by complaint history, tariff, and subscription tenure.
- **Evaluate:** inspect five model candidates, precision–recall and ROC curves, confusion matrices, score reliability, and workload trade-offs.
- **Explain:** examine permutation importance, Tree SHAP, and individual feature-reference sensitivity.
- **Predict:** score a single customer record or upload a compatible CSV of up to 50,000 records (10 MB), then export predictions.
- **Monitor:** compare incoming feature distributions against the training split using the population stability index (PSI) and flag out-of-range values.
- **Ask:** retrieve answers from a source-grounded fact catalog; optional local LLM routing selects only validated evidence IDs.
- **Integrate:** use a versioned FastAPI inference API or run batch scoring from the command line.

## Quick start

Prerequisites: Python **3.12** and a terminal. No API key is required for the default workflow.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.release --check
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). The **Overview** opens a retention review queue of 635 real historical holdout records. Inspect a record, filter/search the queue, mark flagged records reviewed, and export review status. Navigate to **Dataset management** and upload [examples/customer_features.csv](examples/customer_features.csv); activate the scored data in the queue. Imported files must match the nine-feature input contract; importing does not retrain the model. The sample records demonstrate the interface, not external evaluation. Technical diagnostics are in the **ML Lab**. Record references identify source rows, not actual customer identities, and review status is session-only. No customer contact or retention action is automated.

A trained model is bundled to make the repository runnable without retraining. Only load this trusted repository's joblib file; do not load arbitrary third-party pickle or joblib artifacts. Use the pinned environment, or rebuild the model if the environment changes.

### Score a CSV from the terminal

```bash
python -m src.cli --input examples/customer_features.csv \
  --output outputs/predictions.csv --drift outputs/drift.csv
```

Outputs include a sequential record number, normalized input features, score, review flag, and out-of-training-range indicator. Existing files are not overwritten. PSI is a screening statistic for distribution changes, not a test of new model performance.

### Run the REST API

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API reference.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/v1/score \
  -H "Content-Type: application/json" \
  --data @examples/customer.json
```

The batch endpoint is `POST /v1/batch` with a JSON body containing a `customers` array of up to 1,000 objects. Requests must match the [input contract](docs/input-contract.md).

## Dataset and methodology

The UCI source contains **3,150 historical telecom records**, of which 495 churned (15.71%). Service features summarize nine months; the binary outcome is recorded at the end of month twelve. The charge field is ordinal, not currency.

1. Inspect missingness, class imbalance, and duplicate candidates through a pandas/SQLite analysis.
2. Use nine raw service features plus three engineered ratios; exclude age, age group, customer status, and the opaque customer-value score.
3. Establish a fixed group-aware holdout (2,515 training / 635 test records), with no overlap of identical model-input fingerprints.
4. Compare a dummy prior, logistic regression, decision tree, random forest, and histogram gradient boosting using fivefold group-aware training cross-validation.
5. Select the winner by training average precision (0.9104 for histogram gradient boosting). Freeze a review threshold of 0.14 using training-only out-of-fold F2.
6. Evaluate the selected model on the holdout; report uncertainty, reliability, cohort diagnostics, SHAP, and permutation importance without using holdout results to retune the model.

Duplicate candidates are retained because the source has no reliable customer IDs. Grouping identical inputs prevents that specific leakage pathway but cannot establish true customer-level or chronological separation.

## Architecture

```mermaid
flowchart LR
    A[UCI data] --> B[Validation and SQL / EDA]
    B --> C[Grouped model training]
    C --> D[Evaluation and SHAP]
    C --> E[Trained model]
    D --> F[Streamlit]
    G[New customer records] --> H[Inference + drift diagnostics]
    E --> H
    H --> F
    H --> I[FastAPI / CLI]
    B --> J[Evidence catalog]
    D --> J
    J --> F
```

See [architecture and operational design](docs/architecture.md) for details.

## Reproduce and test

```bash
python -m src.analytics
python -m src.train
python -m src.explain
python -m src.evaluation
python -m src.figures
python -m src.release
MLFLOW_ALLOW_FILE_STORE=true python -m src.track
python -m unittest discover -s tests -v
```

Training uses a fixed random seed and rebuilds the model and metrics. The SQLite database and MLflow tracking store are generated locally, not committed. The committed JSON and CSV artifacts describe measured experiment results. A reproduced model or artifact may not be byte-identical across platforms.

To open the executed notebook locally:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/RetainIQ_Walkthrough.ipynb
```

Re-running the notebook executes training and updates some repository artifacts. Re-run the reproduction sequence to regenerate the complete model and release manifest afterward.

GitHub Actions is configured to validate committed artifact checksums and run the test suite on each push or pull request. The workflow is supplied but has not run on GitHub yet.

## Optional local AI

The default insight assistant uses deterministic retrieval from versioned evidence, with source references, and needs no LLM. If an [Ollama](https://ollama.com/) server and a compatible local model are installed, set `OLLAMA_MODEL` to the local model tag and launch Streamlit. The assistant can use the model to route questions to validated evidence IDs; the displayed facts are rendered from stored artifacts, never generated metrics. The optional HTTP contract has mocked tests, but live local LLM inference has not been verified.

## Container and deployment

```bash
docker build -t retainiq .
docker run --rm -p 127.0.0.1:8501:8501 retainiq
```

Docker packaging is provided (not built in the development environment). The dashboard requires a Python runtime. It is not a static GitHub Pages site and has not been publicly deployed. Local-only inference is the recommended default for any private data.

## Repository structure

```text
retainiq/
├── app.py                    # Streamlit application
├── src/                      # Training, analysis, API, CLI, monitoring and explanations
├── data/                     # Original UCI data and attribution
├── notebooks/                # Executed research walkthrough
├── artifacts/                # Model, metrics, predictions and integrity manifest
├── reports/                  # SQL queries and computed analytics
├── examples/                 # Real, compatible input records
├── docs/                     # Model card, architecture, input contract, evaluation figure
├── tests/                    # Data, leakage, scoring, API, CLI and application checks
└── .github/workflows/        # CI configuration
```

## Limitations and responsible use

RetainIQ is a historical research and portfolio prototype, not a validated commercial decision system. Scores are not proven calibrated real-world probabilities; associations do not establish causal effects. The source has no currency revenue, intervention outcomes, or future cohort. There is no demonstrated impact on business retention, fairness, or external generalization.

The score should support human review rather than autonomous customer decisions. Uploads must match the nine historical feature definitions; arbitrary datasets are not automatically trained or mapped. Do not upload confidential customer data to an untrusted public deployment. See [security and privacy notes](SECURITY.md) and the [model card](docs/model-card.md).

## Author and attribution

**Shourya Grover** · B.Tech CSE (Data Science), Bennett University · Class of 2028

[GitHub profile](https://github.com/shourya242)

AI-assisted portfolio implementation; the research walkthrough documents the code, data, assumptions, and measured model results for review and reproduction.

**Dataset:** Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Licensed CC BY 4.0. See [data attribution](data/README.md). No separate open-source software license is granted in this release.
