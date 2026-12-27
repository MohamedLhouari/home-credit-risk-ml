# Phase 2 | Data audit

The audit runs locally with `python -m home_credit.phase2` from the repository
root after the [Windows setup](../README.md#run-on-windows). The CLI reads
`configs/default.toml` unless given `--config`. No credentials or external
services are used. Open `artifacts/reports/eda.html` in a browser to inspect
the results. The same aggregates are in `artifacts/reports/quality.json`.

## Inputs and grain

The table below records the 2026-12-26 run. Counts are observations from this
export. The program does not hard-code these counts as acceptance thresholds.

| CSV under `data/raw/` | Rows | Fields | Meaning of one row |
| --- | ---: | ---: | --- |
| application_train.csv | 307,511 | 122 | Labeled application |
| application_test.csv | 48,744 | 121 | Unlabeled application |
| bureau.csv | 1,716,428 | 17 | Bureau loan |
| bureau_balance.csv | 27,299,925 | 3 | Bureau loan status for a month |
| previous_application.csv | 1,670,214 | 37 | Previous application |
| POS_CASH_balance.csv | 10,001,358 | 8 | Monthly POS or cash loan status |
| credit_card_balance.csv | 3,840,312 | 23 | Monthly card balance |
| installments_payments.csv | 13,605,401 | 8 | Payment record, possibly a partial payment |
| sample_submission.csv | 48,744 | 2 | Expected test ID and submission placeholder |
| HomeCredit_columns_description.csv | 219 | 5 | Dictionary entry read as Windows-1252 |

The first eight files become separate Parquet tables. The last two remain
reference files. Only the ID column of the submission template is read as data.

## Validation policy

- [Header contracts](../src/home_credit/validation/contracts.py) cover all ten
  files. Missing, added, duplicated or reordered columns stop the run. Review
  upstream changes before revising these contracts.
- DuckDB parses all business rows with explicit types. Status codes stay
  strings. Blank fields become null. IDs must be positive integers. Numeric
  predictors use double precision and must be finite when present. Row counts
  returned by the writer are checked against Parquet reads.
- Pandera checks every application using a small pandas projection of ID,
  income, credit and the training label where present. IDs must be unique
  within each file and disjoint between files. Both binary labels must occur.
  Test must have no target field. Submission and test IDs must match exactly
  including multiplicities, independent of file order.
- Parent keys `SK_ID_BUREAU` and `SK_ID_PREV` are unique in their respective
  tables. Conflicting applicant IDs for a known previous loan stop the run.
  Absent parents are counted and retained. The audit never imputes, clips,
  removes rows or constructs model features.

## Relationship coverage

| Child | Parent key checked | Rows without a matching parent |
| --- | --- | ---: |
| bureau | Application ID | 0 |
| previous_application | Application ID | 0 |
| bureau_balance | Bureau loan ID | 3,120,184 |
| POS_CASH_balance | Previous loan ID and application ID | 340,561 |
| credit_card_balance | Previous loan ID and application ID | 1,082,816 |
| installments_payments | Previous loan ID and application ID | 1,250,826 |

These are child row counts, not counts of distinct loans or applicants.
All three tables with previous loan IDs have complete application ID coverage
and zero conflicting IDs among loans present in the parent table. An inner
join to previous applications would silently discard usable history.
Bureau balances lack a direct applicant key. An unmatched bureau loan cannot
be assigned to an applicant from the current files. The reason for incomplete
coverage is unknown.

For Phase 3, document the time cutoff and eligible rows per source before
aggregating. A direct applicant join to repeated history rows would multiply
applications. Each applicant-level join must preserve uniqueness, count and
the exact set of application IDs.

## Training observations

- Of 307,511 labels, 24,825 are positive (8.07%). A majority-class prediction
  can appear accurate while missing every positive. Keep stratification and
  report both ROC-AUC and PR-AUC during model comparison.
- Cash loans have 23,221 positives among 278,232 rows (8.35%). Revolving loans
  have 1,604 among 29,279 (5.48%). These descriptive differences do not
  establish a causal effect or justify a lending policy.
- 67 fields have missing values and 41 exceed 50% missingness. The three
  COMMONAREA summaries are each 69.87% missing. Missing values may reflect
  availability or selection mechanisms. Defer learned preprocessing to folds.
- 55,374 rows contain `DAYS_EMPLOYED = 365243`. Treat this as a candidate
  sentinel requiring review. Four `CODE_GENDER` values are `XNA`. Retain the
  original values and review sensitive variables and proxies before modeling.
- Median income is 147,150, the 99th percentile is 472,500 and the maximum is
  117,000,000. Investigate extreme values before selecting a transformation.
  No threshold has been learned or applied.

## Resource use and reruns

The default configuration uses two threads and a 512 MB DuckDB memory budget.
Python, pandas and some DuckDB allocations use additional memory. Files are
processed one at a time with up to 256 MB of temporary DuckDB spill. Before
each conversion the pipeline checks for space equal to the current CSV size
plus 512 MiB. Keep space for staging alongside an existing run.

All tables and reports are staged until validation succeeds. Publication
replaces each output separately. If interrupted during replacement, rerun
before consuming outputs. Avoid running two writers concurrently. Parallel
conversion can change row order and compressed sizes. Compare keys and
aggregates across runs and never align applicants by row position.

The report covers structure and descriptive patterns. It cannot certify
point-in-time availability, fairness or suitability for real credit decisions.
