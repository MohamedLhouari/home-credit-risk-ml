# Phase 4 | CPU baseline benchmark

Run `python -m home_credit.phase4` from the repository root after Phase 3.
Use the Python 3.11 environment described in the [README](../README.md).
The benchmark uses local labeled features, keyed labels and the Phase 3
schema. It never loads the unlabeled Kaggle feature matrix.

## Fixed evaluation protocol

1. Check ID uniqueness, schema, finite predictors, binary labels and equal
   ID sets before a one-to-one join. Sort on `SK_ID_CURR` before splitting.
   Keep the key outside the predictor list. Cast numeric inputs to float32.
2. With seed 42, stratify a 20% validation holdout. Assign each remaining
   application to one of three shuffled stratified folds. Save assignments
   to `artifacts/splits/phase4.parquet`. A rerun verifies that the generated
   mapping agrees with the existing file. A mismatch stops the run.
3. For each of four models, compare all 48 predictors with the same set
   excluding the four `BB_` fields. Fit each pipeline from scratch on two
   folds and predict the third. The report stores per-fold metrics, their
   arithmetic mean and sample standard deviation, and pooled out-of-fold
   diagnostics. Fold dispersion is not a confidence interval.
4. Fit the four prespecified full pipelines on the entire development set.
   Evaluate on the reserved validation rows. There is no early stopping,
   resampling, class weighting, tuning, calibration fit or threshold search.
   Keep the holdout out of all future fitting and tuning. Its reported scores
   have now been seen, so an independent test is still needed for a final claim.

| Assignment | Applications | Positives |
| --- | ---: | ---: |
| Development fold 0 | 82,003 | 6,620 |
| Development fold 1 | 82,003 | 6,620 |
| Development fold 2 | 82,002 | 6,620 |
| Holdout (code -1) | 61,503 | 4,965 |

## Models and preprocessing

[Model definitions](../src/home_credit/training/models.py) specify all overrides.
The locked versions in `constraints.txt` determine library defaults. The
benchmark fits one model at a time with a maximum of two training threads.

- **Dummy** predicts the fitting sample's positive proportion for every row.
- **Logistic regression** uses fold-specific median imputation, indicators for
  missing numeric fields and standardization, with the L-BFGS solver and up
  to 500 iterations.
- **LightGBM** uses 100 trees, a learning rate of 0.08, 31 leaves and a minimum
  of 50 observations per leaf. Deterministic CPU training uses column-wise histograms.
- **XGBoost** uses 100 histogram trees on the CPU, a learning rate of 0.08
  and maximum depth 5. Both boosting libraries handle numeric nulls natively.
- All three feature-based estimators use one-hot encoding of contract type.
  Fit the vocabulary on the training fold. An unseen category maps to zeros.

## Measured results on the local labeled export

ROC-AUC is the primary ranking metric. The CV column shows mean ± sample
standard deviation. All remaining columns refer to the 61,503 held-out rows.
AP summarizes the precision-recall curve as non-interpolated average precision,
weighting precision by each recall increment. Precision, recall and F1 use
a fixed threshold of 0.50. Undefined precision is reported as zero.
Brier is the mean squared probability error. Lower is better.

| Model | CV ROC-AUC | ROC-AUC | AP | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy | 0.50000 ± 0.00000 | 0.50000 | 0.08073 | 0.00000 | 0.00000 | 0.00000 | 0.07421 |
| Logistic | 0.75202 ± 0.00092 | 0.75549 | 0.24103 | 0.59494 | 0.01893 | 0.03670 | 0.06793 |
| LightGBM | 0.76752 ± 0.00194 | 0.77216 | 0.26299 | 0.56746 | 0.02880 | 0.05482 | 0.06681 |
| XGBoost | 0.76567 ± 0.00095 | 0.76981 | 0.26355 | 0.59574 | 0.02256 | 0.04347 | 0.06690 |

LightGBM ranked first by mean CV ROC-AUC and holdout ROC-AUC. XGBoost had
slightly higher holdout AP. The small gaps do not establish superiority on
future applicants. At 0.50, LightGBM flagged 252 applications, including
143 true positives and 109 false positives. It missed 4,822 positives.
ROC-AUC measures ordering across thresholds. It does not determine a useful
operating point. Any future threshold study should use development predictions
and explicit error costs.

The report includes equal-width reliability bins of width 0.1. In the
LightGBM 0.1–0.2 bin, 9,947 cases averaged 13.93% predicted risk versus
14.81% observed. Only five cases fell in the 0.7–0.8 bin. Interpret the
upper tail cautiously. Brier reflects both discrimination and calibration.

## Monthly bureau balance sensitivity

Coverage differed by 56.75 percentage points between Kaggle train and test
in [Phase 3](features.md). The comparison below uses development data only.
The delta is the mean ROC-AUC with all fields minus the mean without
`BB_SNAPSHOTS`, `BB_RECENCY_MONTHS`, `BB_DELINQUENT_SHARE` and `BB_WORST_BUCKET`.

| Model | Full (48) | Without BB (44) | Delta |
| --- | ---: | ---: | ---: |
| Dummy | 0.500000 | 0.500000 | 0.000000 |
| Logistic | 0.752024 | 0.751958 | +0.000066 |
| LightGBM | 0.767516 | 0.767324 | +0.000192 |
| XGBoost | 0.765671 | 0.765546 | +0.000125 |

All gains are below 0.0002. For the full LightGBM model, pooled out-of-fold
ROC-AUC was 0.7610 among applicants with eligible bureau balance records and
0.7702 among those without. Population composition may differ. The ablation
cannot establish transportability to the unlabeled test population.

## Local outputs and limitations

- `artifacts/models/phase4/*.joblib` contains four fitted development pipelines.
  Load only trusted, locally generated files in a matching environment.
- `artifacts/reports/benchmark.json` contains the protocol, predictor list,
  aggregate fold and holdout scores, coverage subgroups and reliability bins.
  `benchmark.html` presents the comparisons and reliability plots offline.
- The report and models are staged before publication. Files are replaced
  individually. Use one writer and rerun after an interrupted publication.
- Random stratification cannot measure future time drift. The application key
  cannot establish person-level separation across distinct applications.
  Independent validation, fairness analysis, review of source availability
  and operational safeguards remain necessary before real credit decisions.
