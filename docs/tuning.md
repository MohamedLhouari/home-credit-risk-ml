# Phase 5 | Tuning, calibration and explanations

The local experiment uses the [Phase 4 benchmark](benchmark.md), all 48
predictors and the same three stratified development folds. It does not open
the Kaggle test matrix. The holdout has already been inspected in Phase 4.
These are comparisons on a reused validation set. Independent evaluation is
still required for any claim about future applicants.

## Reproduce the experiment

From the repository root, use the Python 3.11 environment and pinned packages
in the [README](../README.md). Run Phase 4 first to create the split file.

```powershell
.\.venv311\Scripts\python.exe -m home_credit.phase5 --trials 4
Invoke-Item .\artifacts\reports\phase5.html
```

The same workflow can be run in two steps to resume after a completed search.

```powershell
.\.venv311\Scripts\python.exe -m home_credit.training.tuning --trials 4
.\.venv311\Scripts\python.exe -m home_credit.phase5 --reuse-search
```

The search writes `artifacts/reports/search.json` after both studies finish.
Reuse checks the seed, column list, development size, trial rankings and
selected fold metrics. Rerun the whole search if features or dependencies
change. The replay check is not a full data versioning system.

## Study design

- Seed 42, 246,008 development applications and 61,503 held-out applications.
  Sampling and model training are sequential, with up to two CPU threads.
- Two Optuna TPE studies use four trials each. Trial zero reproduces the
  original configuration. Two startup trials include that baseline.
  Each fit starts with a fresh preprocessing pipeline. The objective is
  the arithmetic mean of three fold ROC-AUC scores.
- The [search space](../src/home_credit/training/tuning.py) uses 100–220 trees
  in steps of 40, a log-uniform learning rate of 0.035–0.10 and L2 regularization
  from 0 to 8. LightGBM also varies leaves (16–48) and minimum child samples
  (30–180). XGBoost varies depth (3–6) and minimum child weight (1–25).
- Replay the winner of each family to generate out-of-fold probabilities.
  Fit two final tree pipelines on all development rows. The eight trials,
  six replay fits and two refits total 32 tree fits.
- The model family with the largest development CV score is selected before
  validation. Four trials are a small local search budget. The maximum CV
  estimate is subject to selection optimism.

| Family | Baseline mean CV ROC-AUC | Best mean CV ROC-AUC | Change | Trial |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 0.767516 | 0.769055 | +0.001539 | 1 |
| XGBoost | 0.765671 | 0.768335 | +0.002664 | 3 |

Both selected trials used 140 trees. LightGBM used 35 leaves, 53 minimum
child samples, a learning rate of 0.094957 and L2 of 5.855952. XGBoost used
depth 6, minimum child weight 21, a learning rate of 0.097214 and L2 of
5.519798. Full precision is retained in the local checkpoint.

## Calibration and threshold experiment

[Calibration code](../src/home_credit/evaluation/calibration.py) clips raw
probabilities to [0.0000001, 0.9999999] solely for taking log odds. A
one-variable logistic regression learns a slope and intercept from development
out-of-fold scores and labels. It maps raw scores to calibrated probabilities.
The illustrative cutoff maximizes F1 over observed calibrated development
scores. Ties use the largest cutoff. Both cutoffs and calibrators are frozen
before holdout scoring. Calibration, threshold selection and tuning share
development rows, so their development scores are not an independent estimate.

| Model on validation | ROC-AUC | Average precision | Raw Brier | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 0.773369 | 0.264385 | 0.06672055 | 0.06672113 |
| XGBoost | 0.773428 | 0.266065 | 0.06670005 | 0.06670178 |

LightGBM won the predefined CV comparison. XGBoost scored about 0.000059
higher on holdout ROC-AUC. This small difference does not establish a
generalizable advantage. Both sigmoid slopes were positive, so calibration
preserved the ordering here. Brier increased slightly for both models.
Retain the raw score as a reference and avoid claiming a calibration gain.

The following comparisons use the same calibrated probabilities within each
family. Precision, recall and F1 use the indicated cutoff. The report also
includes raw results at 0.50 and nonempty reliability bins of width 0.1.

| Family | Cutoff | Precision | Recall | F1 | True positives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 0.50 | 0.5703 | 0.0294 | 0.0559 | 146 | 110 |
| LightGBM | 0.153879 | 0.2618 | 0.4413 | 0.3287 | 2,191 | 6,177 |
| XGBoost | 0.50 | 0.5688 | 0.0308 | 0.0585 | 153 | 116 |
| XGBoost | 0.148238 | 0.2542 | 0.4532 | 0.3257 | 2,250 | 6,600 |

Of 4,965 positives, the adjusted LightGBM cutoff still misses 2,774. The
increase in recall comes with 6,067 additional false positives compared
with the same calibrated model at 0.50. F1 ignores true negatives and does
not represent credit costs, affordability or fairness. These thresholds
are educational examples only.

## TreeSHAP

[Tree explanations](../src/home_credit/explainability/trees.py) use a seeded
sample of 512 validation rows from the CV-selected LightGBM pipeline.
Contributions are additive on the raw log-odds scale, before calibration.
Applying the logistic function to the base value plus all contributions
reproduced the raw probability within a maximum absolute error of 1.14e-15.
The XGBoost path uses its native TreeSHAP contributions wrapped in a SHAP
explanation. Both paths check reconstruction with tolerance 1e-5.

| Transformed field | Mean absolute SHAP contribution |
| --- | ---: |
| EXT_SOURCE_2 | 0.32181 |
| EXT_SOURCE_3 | 0.28057 |
| EXT_SOURCE_1 | 0.18543 |
| EMPLOYMENT_DAYS | 0.11952 |
| PREV_MEAN_GRANTED_RATIO | 0.11839 |
| PAY_LATE_SHARE | 0.11807 |

The HTML report shows the ten largest mean absolute contributions and a
signed explanation of the first sampled row. It omits application IDs and
raw feature values. For this example the base log odds were -2.8570 and
the reconstructed raw probability was 4.45%. Attribution describes the
model, not causation. The three leading features are external scores whose
construction and historical availability need independent review. This
sample cannot establish stability across groups or fairness.

## Tracking and artifacts

The lightweight MLflow client records one parent and eight trial runs after
evaluation. Each child records the trial parameters, the objective and metrics
at each fold step. The parent records holdout metrics, library versions and
copies of the three reports. Tracking is local to `artifacts/mlflow/tracking.db`
and `artifacts/mlflow/files/`. Telemetry is disabled. No remote service or
MLflow web server is required.

Inspect the latest local experiment with the installed client.

```python
from pathlib import Path
from home_credit.tracking.local import local_client

client = local_client(Path("artifacts/mlflow"))
experiment = client.get_experiment_by_name("home-credit-phase5")
for run in client.search_runs([experiment.experiment_id], max_results=9):
    print(run.info.run_name, run.info.status, run.data.metrics.get("cv_roc_auc"))
```

- `artifacts/reports/phase5.json` includes the parent run ID, best parameters,
  raw and calibrated metrics, classification counts, reliability bins and SHAP.
- `artifacts/reports/phase5.html` presents the comparison offline.
- `artifacts/models/phase5/{lightgbm,xgboost}.joblib` contain fitted development
  pipelines, calibration mappings and thresholds. Only load trusted local
  files in the matching environment. The wrapper's `predict_proba` returns
  calibrated probabilities. Its `pipeline.predict_proba` returns raw scores.
- Reruns create a new MLflow parent and replace the latest local reports and
  model files. Keep the tracking store and all generated files out of Git.
