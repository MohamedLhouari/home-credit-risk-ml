# Contributor instructions

## Workflow

- Inspect the working tree and read `PROJECT_STATUS.md` before editing. Preserve
  existing work, local datasets and environments.
- Work on one approved phase at a time. Before each phase, explain the goal,
  design choices, planned files and deliverables in French. Wait for approval.
- Write repository documentation, comments and docstrings in English.
  Explain decisions and interview-relevant trade-offs to the user in French.
- Update `PROJECT_STATUS.md` after each phase with decisions, verified outputs,
  known issues and next steps. Suggest a commit message and stop for feedback.
  Never commit, push or download data without explicit approval.

## Implementation

- Target Python 3.11 on a Windows CPU laptop. Use typed, documented modules
  in `src/home_credit/`. Add dependencies only when required by the current phase.
- Keep ingestion, validation, feature engineering, training, evaluation and
  inference separate. Keep reusable logic out of notebooks. Avoid import-time I/O.
- Resolve input and output directories through the project configuration.
  Prefer column projection, DuckDB aggregation and Parquet for large tables.
  Avoid loading all relational CSVs into memory together.
- Keep private credentials, raw and processed data, predictions, model files
  and experiment logs out of Git. Only invented fixtures belong in tests.
  Review staged paths before any authorized commit.

## Data and evaluation

- Treat raw files as immutable. Require one non-null, unique `SK_ID_CURR` per
  application and disjoint train and test IDs. Keep test unlabeled.
- Repeated applicant IDs are expected in history tables. Aggregate each
  history to the required grain before joining. Check key uniqueness, row
  count and equality of applicant ID sets before and after each applicant join.
- Exclude IDs, labels and information unavailable at application time from
  predictors. Fit learned preprocessing on each training fold only.
- Reuse a fixed stratified holdout and identical stratified cross-validation
  folds for model comparison. Tune only within training data. Report ROC-AUC
  first, plus PR-AUC, precision, recall, F1 and calibration. Never invent results.
- Document limitations, fairness risks and the need for independent validation.

## Verification

Use `.\.venv311\Scripts\python.exe -m unittest discover -s tests -v` from the
repository root after implementation. Run `.\.venv311\Scripts\python.exe -m pip check`
after dependency changes. Keep the default suite offline and independent of
Kaggle data and credentials. Report failures and skipped checks explicitly.
