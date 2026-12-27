# Phase 3 | Applicant features

Run `python -m home_credit.phase3` from the repository root with the Python
3.11 environment after [Phase 2](data-audit.md). No credentials, source CSVs
or new dependencies are needed for this step. Use `--config` to select a
different TOML file. The CLI reads all eight Parquet tables in `data/interim/`.

## Output contract

| Local file | Rows | Columns and use |
| --- | ---: | --- |
| `data/processed/features_train.parquet` | 307,511 | Application key and 48 predictors |
| `data/processed/features_test.parquet` | 48,744 | Same ordered schema, no labels |
| `data/processed/labels_train.parquet` | 307,511 | Application key and binary TARGET |
| `artifacts/reports/features.json` | Aggregate report | Predictor types, source counts, relationship gaps and join checks |

Use the keys of the report's `predictors` object as the ordered model input
list. Join training labels by `SK_ID_CURR` with a one-to-one check. Never
assume row position aligns independent files. The key identifies a current
application in this dataset. It cannot establish that two applications do
not belong to the same person.

## Application features

The [projection](../src/home_credit/features/application.py) explicitly selects
19 fields and expressions. It is the same for train and test. Calculations
depend only on the current row. No distribution is estimated at this stage.

| Predictor group | Definition |
| --- | --- |
| Contract and amounts | `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` |
| External information | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` and their per-row `EXT_MISSING_COUNT` |
| Inquiry counts | `AMT_REQ_CREDIT_BUREAU_MON` and `AMT_REQ_CREDIT_BUREAU_YEAR` as supplied |
| Employment | `EMPLOYMENT_DAYS` negates nonpositive day offsets. Positive offsets become null. `EMPLOYMENT_SENTINEL` identifies 365243 and remains null for missing source values |
| Other durations | `REGISTRATION_DAYS` and `PHONE_CHANGE_DAYS` negate nonpositive offsets and reject positive offsets as null |
| Financial ratios | `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `ANNUITY_TO_CREDIT`, `CREDIT_TO_GOODS` divide the named amounts only when the denominator is positive |

Amounts retain their source units. The annuity-to-income ratio is descriptive.
Without verified payment and income periods it cannot establish affordability.

## Historical eligibility and aggregation

[History SQL](../src/home_credit/features/history.py) uses the current application
as time zero. Historical dates must be strictly negative. Unknown dates,
day zero and month zero are excluded for the relevant cutoff fields.
Recency is the negative of the latest eligible offset. A count of zero means
there are no eligible records. Other statistics remain null when undefined.

| Source | Eligibility and weighting | Predictors |
| --- | --- | --- |
| Bureau loans | Both credit date and bureau update precede the application. Each loan has one vote. Avoid summing amounts across currencies | `BUREAU_LOANS`, `BUREAU_RECENCY_DAYS`, `BUREAU_ACTIVE_SHARE`, `BUREAU_MAX_DPD`, `BUREAU_MEAN_DEBT_RATIO` (debt / positive original credit) |
| Bureau balances | Prior month with an eligible bureau loan. Each loan-month record counts. Codes C and X count toward coverage and recency. Only codes 0–5 enter the delinquency share and worst bucket | `BB_SNAPSHOTS`, `BB_RECENCY_MONTHS`, `BB_DELINQUENT_SHARE` (codes 1–5), `BB_WORST_BUCKET` |
| Previous applications | Prior decision. Ignore subsequent performance and termination fields. Granted ratios apply to approved loans with positive requested amounts | `PREV_APPLICATIONS`, `PREV_RECENCY_DAYS`, `PREV_APPROVAL_SHARE`, `PREV_REFUSAL_SHARE`, `PREV_MEAN_REQUESTED`, `PREV_MEAN_GRANTED_RATIO` |
| Installment payments | Both due and payment dates precede the application. Late means payment date after due date. Partial payments count separately. Unobserved payments do not imply delinquency | `PAY_RECORDS`, `PAY_RECENCY_DAYS`, `PAY_LATE_SHARE`, `PAY_MAX_LATE_DAYS`, `PAY_MEAN_AMOUNT` |
| POS and cash | Prior loan-month records. Late means days past due (DPD) above zero | `POS_SNAPSHOTS`, `POS_RECENCY_MONTHS`, `POS_LATE_SHARE`, `POS_MAX_DPD` |
| Credit cards | Prior card-month records. Same DPD rule. Utilization averages balance / positive credit limit, without clipping | `CARD_SNAPSHOTS`, `CARD_RECENCY_MONTHS`, `CARD_LATE_SHARE`, `CARD_MAX_DPD`, `CARD_MEAN_UTILIZATION` |

Averages omit missing values. Monthly statistics are weighted by observed
records, so loans with long histories contribute more. No missing months
are filled. The bureau status code 5 can include write-offs. Its value is
an ordinal bucket, not an exact number of days.

Bureau balances have no direct current application key. A unique bureau loan
is required to attribute them. Payment, POS and card records include that
key directly. Their dated rows remain eligible when the previous loan is
absent. If the parent is present, its decision must precede the application.
Conflicting parent and child applicant IDs stop the run.

## Measured coverage on the local export

Coverage is the percentage of applications with at least one eligible row.
Excluded rows can fail multiple rules. The totals count each excluded row once.

| Source | Eligible rows | Excluded rows | Train coverage | Test coverage |
| --- | ---: | ---: | ---: | ---: |
| Bureau | 1,715,782 | 646 | 85.68% | 86.81% |
| Bureau balance | 23,587,656 | 3,712,269 | 29.93% | 86.68% |
| Previous applications | 1,670,214 | 0 | 94.65% | 98.06% |
| Installments | 13,602,496 | 2,905 | 94.84% | 98.36% |
| POS and cash | 10,001,358 | 0 | 94.12% | 98.08% |
| Credit cards | 3,840,312 | 0 | 28.26% | 34.16% |

The bureau balance coverage gap is 56.75 percentage points. Its cause is
unknown. A model could rely on availability patterns that differ between
populations. In Phase 4, compare performance with and without the four
`BB_` variables using identical training folds. Check coverage subgroups.
Keep model selection independent of Kaggle test outcomes.

## Checks and limitations

- [Assembly](../src/home_credit/features/assembly.py) processes one source at
  a time. Each aggregate must have unique positive keys. Each left join
  checks the input and result against the original split. Unique keys,
  equal counts and no missing original ID jointly prove set equality.
  The two disjoint outputs must account for all eligible events and groups.
- [Validation](../src/home_credit/features/validation.py) checks source names
  and types, label validity, disjoint IDs, output column parity, nonfinite
  predictors and forbidden ID or target columns. The CLI rereads staged
  files and verifies labels against the source before publishing.
- Publication replaces individual files after validation. If interrupted
  during replacement, rerun before consuming the files. Use one writer at a
  time. The 512 MB default is a DuckDB budget, not a process-wide memory cap.
- This is an application-time research assumption. Relative event dates do
  not prove historical availability, publication lag or absence of retrospective
  corrections. External scores have opaque provenance. Review availability and
  fairness independently before considering any real-world use. Excluding
  gender and birth date cannot remove proxy effects.
- Learned imputation, encoding, scaling, feature selection and outlier cutoffs
  belong inside training folds. No model or learned preprocessing is fitted here.
