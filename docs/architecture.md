# System architecture

The project separates a local training workflow from two consumers of the
same fitted pipeline. The scoring API serves prepared applications. The
batch job scores the unlabeled Kaggle test population. Neither path learns
preprocessing or queries a history table during prediction.

## Data flow and boundaries

```mermaid
flowchart TD
    subgraph Local["Private training workspace"]
        CSV["Immutable competition files"] --> QA["Header, type and relationship checks"]
        QA --> PQ["Eight typed Parquet tables"]
        PQ --> APP["Application fields"]
        PQ --> HIST["Six eligible history aggregates"]
        APP --> JOIN["Checked applicant joins"]
        HIST --> JOIN
        JOIN --> TRAIN["Labeled feature matrix + separate labels"]
        JOIN --> TEST["Unlabeled feature matrix"]
        TRAIN --> SPLIT["Persisted stratified assignment"]
        SPLIT --> DEV["Development folds"]
        SPLIT --> VAL["Fixed holdout"]
        DEV --> CV["Fold pipelines and Optuna"]
        CV --> BEST["Winner by development ROC-AUC"]
        CV --> OOF["Out-of-fold calibration and cutoff"]
        BEST --> BUNDLE["Fitted pipeline bundle"]
        OOF --> BUNDLE
        VAL --> REPORT["Validation metrics and SHAP"]
        BUNDLE --> REPORT
        REPORT --> TRACK["Local MLflow and reports"]
    end
    TEST --> BATCH["Chunked batch scoring"]
    BUNDLE --> BATCH
    BATCH --> FILE["Private submission"]
    subgraph Demo["Local demonstration"]
        UI["Streamlit synthetic profiles"] -->|48 validated fields| API["FastAPI"]
        API -->|Raw score and local SHAP| UI
    end
    BUNDLE --> API
    REPORT -->|Aggregate metrics| UI
```

## Contracts at each boundary

| Boundary | Invariant | Enforcement |
| --- | --- | --- |
| Source to Parquet | Explicit schemas, non-null unique application keys, disjoint splits, test has no target | [Audit](data-audit.md) and [validation](../src/home_credit/validation/) |
| History to applicant | Historical eligibility precedes aggregation. Every join preserves row count, uniqueness and the exact key set | [History rules](features.md) and [feature checks](../src/home_credit/features/validation.py) |
| Features to training | Join labels by key, keep IDs outside predictors and save the split by ID | [Training data](../src/home_credit/training/data.py) |
| Development to validation | Train transformations on fold training rows. Select models and cutoffs using development rows only | [Models](../src/home_credit/training/models.py) and [tuning](tuning.md) |
| Fitted bundle to serving | Verify winner family, ordered fields, class order and fitted parameters. Share numeric precision and prediction code | [Scoring](../src/home_credit/inference/scoring.py) |
| Request to score | Require 48 keys, reject IDs and labels, validate ranges, missingness and ratios. No fitting | [Feature schema](../src/home_credit/inference/schema.py) |
| Score to explanation | Recover the raw probability within 1e-5 from the sigmoid of base log odds plus all contributions | [TreeSHAP](../src/home_credit/explainability/trees.py) |
| Batch to CSV | Exact template order and ID population, finite probabilities and read-back verification before replacement | [Submission](../src/home_credit/inference/submission.py) |

## Why the boundaries matter

**Applicant grain.** One application can have many loans and many monthly
balances per loan. Joining both histories directly would multiply rows and
overweight applicants with long histories. The pipeline maps monthly bureau
records through eligible loans and produces one summary per applicant before
joining. It excludes month zero and later observations where an offset
defines eligibility. These checks cannot independently prove that every
external score was historically available.

**Evaluation.** The assignment file under `artifacts/splits/` fixes a 20%
holdout and three development folds. A saved split is checked before reuse.
Fold-local pipelines contain the learned imputers, scalers and encoders
used by each model. Tuning, sigmoid fitting and illustrative threshold
selection share development data. Repeated holdout inspection and a small
search budget limit generalization claims.

**CPU and memory.** DuckDB filters and groups the projected history columns
before pandas receives model inputs. Numeric model columns use float32.
The default configuration limits DuckDB to two threads and 512 MB. Training
still materializes applicant-level matrices. The batch job reads 2,048
test rows per chunk by default and retains an ID-to-score mapping for export.
One API process loads the trusted pipeline once and serializes CPU inference
with a lock. This favors modest hardware over concurrent throughput.

**Serving and traceability.** Streamlit varies only four financial amounts
and three invented histories. Its client calls one endpoint for the score
and local terms. It displays validation metrics only when the Phase 5 winner
and Phase 6 digest agree with the running API. The Phase 5 report has no
separate bundle digest. Keep a run's reports and models together. A digest
can identify a file but cannot establish that it came from a trusted source.

## Repository map

| Location | Role |
| --- | --- |
| `configs/default.toml`, `src/home_credit/config.py` | Root paths, seed and resource settings |
| `src/home_credit/phase2.py` through `phase6.py` | Repeatable command entry points |
| `ingestion/`, `validation/`, `profiling/`, `features/` under the package | Typed inputs, quality checks, descriptive reports and history aggregates |
| `training/`, `evaluation/`, `tracking/`, `explainability/` under the package | Pipelines, partitioning, comparisons, tracking and TreeSHAP |
| `inference/`, `api/`, `dashboard/` under the package | Shared scoring, contracts and synthetic client |
| `dashboard/`, `.streamlit/`, `examples/` | UI entry point, presentation and invented request |
| `tests/` | Offline unit and integration suite, synthetic model and service checks |
| `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml` | [Packaging and verification](delivery.md) |
| `data/`, `artifacts/` | Private inputs, intermediate data, tracking, reports and predictions outside Git |
