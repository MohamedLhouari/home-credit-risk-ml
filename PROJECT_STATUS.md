# Project status

**2026-12-27 | Phases 1–8 implemented. Local Windows and Docker checks passed.**

See [GitHub Actions](https://github.com/MohamedLhouari/home-credit-risk-ml/actions/workflows/ci.yml)
for the hosted checks on each published commit. The verification results below
describe the local runs before the first publication.

## Phase 8 | Packaging, CI and portfolio documentation

The [README](README.md) presents the recorded validation results and a
reproducible Windows workflow. The [architecture](docs/architecture.md)
and [delivery guide](docs/delivery.md) describe the data boundaries, local
services, container checks and a synthetic demonstration without Kaggle data.

### Decisions and deliverables

- Installed project 0.8.0. Linux x86-64 selects the CPU-only XGBoost 3.1.3
  wheel. Windows retains the standard wheel. Training reports use the version
  of the imported module. No model was retrained on competition data.
- Added a shared non-root Python 3.11 image, a build context allowlist and
  two Compose services. Only the API mounts the model directory. Reports
  and models are mounted read-only and published ports bind to loopback.
- Added Windows package, lint and test checks plus a Linux container job in
  [GitHub Actions](.github/workflows/ci.yml). The Linux job runs the suite
  with external networking disabled after building. Its temporary model,
  inference report and submission come from invented rows.
- Reused the synthetic inference fixture for the delivery tests. The export
  command rejects an existing destination. The service check verifies model
  identity and the displayed probability. Synthetic scores have no validation claim.

### Verified results on Windows

| Check | Result |
| --- | --- |
| Python 3.11.9 | 58 offline tests passed in 78.451 seconds, no skips. The first run exposed a relative AppTest path error. After using an absolute path, both targeted checks and the full suite passed |
| Package isolation | Built and installed a non-editable wheel into a temporary directory with existing dependencies. The fixture CLI and four smoke and delivery tests passed in a workspace without local data or models. Tests took 6.865 seconds |
| Code quality | pip check passed. Ruff 0.13.3 passed lint and formatting for 66 files |
| Linux dependency resolution | uv 0.14.0 resolved 82 binary packages for Python 3.11 on Linux x86-64, including xgboost-cpu and no CUDA dependencies |
| Static checks | actionlint 1.7.12 passed. Compose 5.8.1 validated both artifact roots, loopback ports and four read-only mounts. Hadolint 2.17.0 passed after pinning OpenMP and using numeric UID 10001 |
| Results integrity | All 42 numeric cells in the README comparison matched the original benchmark and tuning reports. Local model and submission digests matched the inference report |
| Git | No files staged. Local datasets, credentials, generated files and environments excluded. No commit, push or upload |

### Docker runtime verification on Windows

- Docker Desktop 4.103.0, Engine 29.10.2 and Compose 5.8.1 built
  `home-credit-risk:local` for Linux x86-64. The image used Python 3.11.18,
  XGBoost CPU 3.1.3 and UID 10001. Dependency checks passed. The runtime
  image contained no project data, artifacts or test directory.
- All 58 tests passed in 53.166 seconds with `--network none` and the
  tests mounted read-only. No tests were skipped.
- Verified a temporary synthetic Compose stack and shut it down. Then
  verified the trained LightGBM stack with read-only mounts. Both services
  were healthy. The dashboard and API agreed on the model digest and score.
  The invented reference request returned 0.038086063906887964 from both
  `/predict` and `/explain`, matching the Windows result.
- Set Streamlit's displayed browser address to loopback in Compose. Host
  ports remain bound to 127.0.0.1. See the [delivery guide](docs/delivery.md)
  for startup and shutdown.

### Known limits and next checks

- Review the pinned Debian package when updating the base image.
- Check both the Windows and Linux jobs for the commit being reviewed.
  The local checks above do not establish the hosted workflow outcome.
- Streamlit AppTest emitted its non-fatal bare-mode context warning. The
  earlier evaluation and fairness limitations remain in force.

## Phase 7 | Synthetic Streamlit dashboard

The [dashboard guide](docs/dashboard.md) covers startup, a demonstration
sequence, interpretation and failure modes. Run FastAPI and Streamlit from
the repository root in separate PowerShell terminals.

### Decisions and deliverables

- Installed project 0.7.0. Streamlit 1.69.0 is the only new direct dependency.
  Both services run locally. Streamlit telemetry and file watching are disabled.
- Built three invented histories and four amount controls around the public
  example. All four dependent ratios are recomputed and all 48 fields are
  validated. There are no file uploads or applicant lookups.
- Added `POST /explain` for one raw score and its signed local TreeSHAP terms.
  The API shares the existing fitted pipeline, input conversion and CPU lock.
  Native contributions avoid rebuilding an explainer on every interaction.
- Added a separate validation view with raw metrics, Brier comparison,
  interpretation and fairness limitations. Missing or incompatible reports
  suppress metrics. An API error clears the score.

### Verified results on Windows

| Check | Result |
| --- | --- |
| Synthetic scenarios | Reference 3.81%, no bureau loans 5.60%, late payments 6.99% with the same starting amounts and local LightGBM model |
| HTTP consistency | All three raw probabilities exactly matched `/predict`. The sigmoid of the base plus all contributions matched each within 1e-5 |
| Browser | Verified both tabs in headless Edge on loopback. Streamlit health returned `ok`. AppTest exercised selection, adjustment, reset and disconnection |
| Validation view | 61,503 held-out rows. ROC-AUC 0.7734, PR-AUC (AP) 0.2644, Brier 0.0667. At 0.50, precision 0.5759, recall 0.0336 and F1 0.0636 |
| Offline suite | 56 tests passed in 118.940 seconds with no skips. AppTest emitted a non-fatal bare-mode context warning |
| Tooling | pip check found no broken requirements. Ruff passed lint and formatting for 63 files |
| Git | All 44 files under data and artifacts ignored, including two local browser captures. Nothing staged |

### Limits and next step

- Local scoring requires the trusted model. The dashboard checks the Phase 6
  model digest and Phase 5 winner. The Phase 5 report lacks its own model
  digest, so keep reports and bundles together when retraining.
- Synthetic scores illustrate model behavior. They do not measure performance
  or demonstrate causality. Previously inspected holdout metrics require
  independent validation. No real lending use or public deployment.
- Temporary servers were stopped. Await approval for Phase 8 covering
  Docker, offline GitHub Actions, final verification and portfolio documentation.

## Phase 6 | Batch inference and FastAPI

The [inference guide](docs/inference.md) covers the input schema, CSV checks,
API routes and local demonstration. Run `python -m home_credit.phase6` after
Phase 5 to generate the private submission. Use the README to launch the API.

### Decisions and deliverables

- Installed project 0.6.0 with FastAPI 0.168.5, Pydantic 2.14.4 and Uvicorn
  0.58.0 promoted to direct dependencies. No extra HTTP testing library is needed.
- Reused the LightGBM pipeline selected by Phase 5 development CV. Return raw
  positive-class probabilities because calibration slightly worsened Brier
  error. The model was not refitted. No threshold or credit decision is served.
- One strict schema and scoring implementation handles both paths. The API
  accepts 48 prepared fields without IDs or labels and batches of 1–128.
- Created `artifacts/predictions/submission.csv`, `artifacts/reports/inference.json`
  and a shareable synthetic request in `examples/application.json`.

### Verified results on Windows

| Check | Result |
| --- | --- |
| Submission | 48,744 unique application IDs in exact template order. All scores matched direct model predictions |
| Repeatability | Chunk sizes 1,000 and 2,048 produced byte-identical CSVs |
| Score range | Minimum 0.003552, mean 0.075826, maximum 0.731699 |
| HTTP | Loopback batch of 32 and three single requests matched direct scores. OpenAPI declared 48 required fields. Invalid requests returned 422 |
| Tests | 51 passed in 67.793 seconds in isolated Python mode. pip check, Ruff lint and formatting passed |
| Git | All 42 local data and artifact files ignored |

### Limits and next step

- No Kaggle upload or test performance claim. The temporary server was stopped
  after verification. The local demonstration has no authentication and
  requires prepared features. It is unsuitable for real credit decisions.
- Await approval for Phase 7. Use synthetic inputs and the shared scoring
  contract for the Streamlit dashboard.

## Phase 5 | Tuning, tracking, calibration and explanations

The [experiment guide](docs/tuning.md) contains the measured comparison,
search configuration, operating points, SHAP interpretation and tracking
instructions. The full command is `python -m home_credit.phase5 --trials 4`.

### Decisions and deliverables

- Installed project 0.5.0 with Optuna 4.6.0, mlflow-skinny 3.19.0 and
  SHAP 0.50.0. The lighter tracking client uses SQLite and no remote server.
  FastAPI and uvicorn arrived as transitive dependencies. No API was built.
- Used the Phase 4 assignment file and 48 predictors. Ran four trials per
  family, including the baseline, and replayed the two selected trials.
  Both baselines matched Phase 4 CV. No Kaggle test data was loaded.
- Selected LightGBM by three-fold development ROC-AUC before holdout scoring.
  Fit sigmoid calibration and choose the illustrative F1 cutoffs using
  out-of-fold predictions on 246,008 development applications only.
- Saved two fitted pipeline bundles in `artifacts/models/phase5/`, three
  reports under `artifacts/reports/` and local MLflow tracking under
  `artifacts/mlflow/`. All generated files remain outside Git.

### Verified results on Windows

| Check | Result |
| --- | --- |
| LightGBM | Mean CV ROC-AUC 0.769055, validation ROC-AUC 0.773369 and AP 0.264385 |
| XGBoost | Mean CV ROC-AUC 0.768335, validation ROC-AUC 0.773428 and AP 0.266065 |
| Threshold study | Calibrated LightGBM at 0.153879 detected 2,191 of 4,965 positive labels with 6,177 false positives |
| Reload | Both local models reproduced raw, calibrated and adjusted metrics and reliability bins |
| Tracking | One completed MLflow parent, eight completed trial runs, three fold ROC-AUC records per trial and three report artifacts |
| Explainability | 512 validation rows, maximum LightGBM probability reconstruction error 1.14e-15. XGBoost path checked separately on 16 rows |
| Checks | 42 isolated offline tests passed. Dependency and Ruff checks passed |

### Limits and next step

- Calibration slightly worsened Brier for both models. The F1 cutoff is an
  experiment, not an approved policy. The validation holdout was reused.
  A small search budget and selection on shared development folds limit
  interpretation. External scores dominated the sampled SHAP ranking.
- Around 1.81 GB of free disk remained at verification. Keep monitoring disk
  use when creating new environments and artifacts.
- Phase 6 subsequently defined and tested the batch and HTTP scoring paths.

## Phase 4 | CPU benchmark

The [benchmark guide](docs/benchmark.md) records all baseline scores, the
monthly bureau balance sensitivity analysis and probability diagnostics.
Run `python -m home_credit.phase4` after Phase 3 with the Python 3.11 environment.

### Decisions and deliverables

- Installed project 0.4.0 with scikit-learn 1.7.2, LightGBM 4.6.0 and
  XGBoost 3.1.3. Updated `constraints.txt` including SciPy, joblib and threadpoolctl.
- Persisted a seed-42 split by application ID. Reserved 61,503 labeled rows
  for validation and assigned 246,008 development rows to three stratified
  folds. The Kaggle test matrix was never loaded by Phase 4.
- Ran 24 fold fits with 48 and 44 predictors and four full-feature development
  refits. Preprocessing was fitted within each pipeline. Two training threads
  and sequential fits kept execution local.
- Wrote four local joblib pipelines, the split Parquet and JSON/HTML reports.
  No row-level predictions were published or committed.

### Verification on Windows

| Check | Result |
| --- | --- |
| Full LightGBM | Mean CV ROC-AUC 0.76752, holdout ROC-AUC 0.77216, AP 0.26299, Brier 0.06681 |
| Holdout at 0.50 | LightGBM identified 143 of 4,965 positive labels, with 109 false positives |
| BB sensitivity | Adding the four fields changed mean ROC-AUC by less than 0.0002 for every model |
| Reverification | Reloaded all four saved models. All six holdout metrics and every reliability bin matched the JSON report exactly |
| Offline checks | 37 tests passed in isolated Python mode, including fixed split reuse, fold-local preprocessing and synthetic model reloads |
| Repository | pip check, Ruff lint and formatting passed. Git ignored all 31 local data, split, model and report files |

### Limits and next step

- Holdout results have been inspected. Keep tuning, calibration fitting and
  threshold selection strictly within development data. Independent evaluation
  is still needed. The 0.50 cutoff misses most positive cases.
- Only about 823 MB remained on C: at verification. A fresh full Phase 2
  conversion needs more staging space. Reuse existing Parquet inputs and
  review disk space before installing additional tools.
- Phase 5 subsequently introduced tuning, tracking, SHAP and calibration.

## Phase 3 | Applicant-level features

The [feature guide](docs/features.md) documents the full schema, timing
assumptions, denominators, handling of missing parents and source coverage.
Run `python -m home_credit.phase3` after Phase 2. No dependencies were added.

### Decisions and deliverables

- Created 19 application predictors and 29 historical predictors across six
  sources. Use `SK_ID_CURR` for alignment only. Labels are in their own file.
- Use strictly negative event offsets for history. Require negative credit
  and update dates for bureau loans. Ignore month zero and undated payments.
  Keep directly attributable histories when previous loan records are absent.
- Aggregate before joining. Count rows at their actual grain, including
  partial payments. Keep undefined rates null and set absent counts to zero.
- Store three local Parquet outputs in `data/processed/`. Publish the ordered
  predictor schema and join diagnostics in `artifacts/reports/features.json`.

### Verification on Windows

| Check | Result |
| --- | --- |
| Two complete local runs | 307,511 train and 48,744 test rows, matching schemas with 48 predictors |
| Join integrity | 12 applicant joins preserved counts, uniqueness and exact ID sets. Eligible event counts reconciled for every source |
| Repeated outputs | Zero discrepant rows in all three keyed files with floating-point tolerance of 1e-10 times max(1, absolute values) |
| Source preservation | Names, byte counts and modification times of 10 raw and 8 interim files unchanged in repeat run |
| Offline tests | 27 passed in Python isolated mode, including date boundaries, invalid ratios, ID substitution, label changes and partial payments |
| Tooling | Dependency check, Ruff lint and formatting checks passed |

### Limits and next step

- Eligible monthly bureau balance coverage differs by 56.75 percentage points
  between train and test. Investigate sensitivity to the four BB predictors
  using identical training folds. The cause of the coverage gap is unknown.
- Relative dates cannot prove publication time. Check historical availability,
  external score provenance and sensitive proxies before any operational use.
- Disk space remains limited (about 1.71 GB free during the repeat check).
- Phase 4 subsequently added shared splits and fold-local training.

## Phase 2 | Data ingestion and exploration

The [data audit guide](docs/data-audit.md) records schemas, relationships,
quality rules, empirical findings and limitations. The [README](README.md)
contains the setup and rerun commands.

### Decisions and deliverables

- Installed the editable project at 0.2.0 with DuckDB 1.4.4, pandas 2.3.3,
  NumPy 2.2.6 and Pandera 0.26.1. Captured resolved versions in `constraints.txt`.
- Process tables sequentially with two DuckDB threads and a 512 MB engine
  budget. Only small application projections and template IDs enter pandas.
- Keep eight business tables in `data/interim/` as separate compressed Parquet
  files. Keep the two reference files out of training. Publish an offline HTML
  report and a JSON audit to `artifacts/reports/` after validation.
- Use a script and self-contained HTML for repeatable exploration without a
  notebook kernel. Do not remove anomalies or learn preprocessing during EDA.

### Verified results on Windows

| Check | Result |
| --- | --- |
| Full local ingestion | 10 input files, 8 Parquet tables, 58,489,893 business rows across multiple grains |
| Storage in second run | 2,683,688,032 CSV bytes to 556,173,307 Parquet bytes, 79.28% smaller |
| Repeatability | Both runs agreed on row counts, missingness, relationship gaps and training summaries. Compressed sizes varied slightly |
| Application IDs | 307,511 train and 48,744 test, unique and disjoint. Submission IDs match test |
| Training labels | 24,825 positive, 282,686 negative, 8.0729% positive |
| Offline checks | 18 tests passed. An all-null synthetic column initially exposed a report error. Filtered counts fixed it and a regression assertion covers it |
| Dependencies | `pip check` passed and all pinned runtime versions matched the environment |
| Inputs | Original names, sizes and modification times unchanged during the second run |

### Phase 2 handoff

- History tables have missing parent records. All matched previous loan IDs
  agree on applicant identity. See the audit guide before designing joins.
- Disk space is limited. Approximately 1.93 GB remained after the second run.
  Staged files require additional space during each run.
- No learned features, splits, model metrics or fairness conclusions exist.
  Review time availability, missing parents, suspected sentinel values and
  sensitive fields before modeling.
- Phase 3 subsequently addressed the application and history feature work
  with explicit join checks.

## Phase 1 | Historical record

### Implemented

- Packaged `home_credit` with a `src/` layout and an editable local installation.
- Added TOML configuration, typed immutable settings, repository guidance,
  Git exclusions, unit tests and synthetic integration smoke tests.
- Documented the proposed eight-phase architecture in [README.md](README.md).

### Decisions

- Use `.venv311` for Python 3.11. The pre-existing `.venv` targets 3.14 and
  remains untouched. Use the explicit interpreter path in PowerShell.
- Phase 1 used standard-library `tomllib`, `dataclasses`, `csv` and `unittest`.
  Setuptools is pinned for the build.
- Start with seed 42. A seed alone cannot reproduce a split if input order
  changes. Record the applicant IDs for each split locally when training starts.
- Keep data and artifacts in separate directory trees. Resolve paths from
  the config file so a change of working directory cannot redirect outputs.

### Verification on Windows

| Check | Observed result |
| --- | --- |
| Interpreter | CPython 3.11.9, 64-bit |
| Editable install | `Successfully installed home-credit-risk-ml-0.1.0` |
| `python -m pip check` | `No broken requirements found.` |
| `python -m unittest discover -s tests -v` | 6 passed, 4 unit and 2 integration |
| Isolated rerun with installed package, tests and config only | All 6 passed without a data directory |
| Temporary fixture mutations | A shared ID and a test label each triggered one expected failure in separate runs |
| `git check-ignore` | All 10 local raw files and 7 representative private or generated paths ignored |

### Environment note

- The default system Python is 3.14. Using it bypasses the intended environment.
