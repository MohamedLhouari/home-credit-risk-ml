# Phase 6 | Batch and HTTP inference

The [scorer](../src/home_credit/inference/scoring.py) reads the winner recorded
in `artifacts/reports/phase5.json`. It loads that family's trusted joblib file
from `artifacts/models/phase5/` and checks class order, ordered feature names,
estimator family and recorded search parameters. Only load models created in
your own environment. A file digest identifies the bytes used for scoring.
It does not authenticate a downloaded model.

The local winner was LightGBM, selected by mean development ROC-AUC in
[Phase 5](tuning.md). Its saved pipeline was trained on 246,008 development
applications. The original holdout remains outside fitting. Both batch and
HTTP call the fitted pipeline's `predict_proba` for class 1. This preserves
training preprocessing and the float32 numeric input convention. We use raw
probabilities because the sigmoid slightly worsened validation Brier error.
The F1 threshold was exploratory. There is no binary lending decision.

## Generate a local submission

From the repository root, complete the [setup](../README.md) and phases 2–5.
Run the following command in PowerShell.

```powershell
.\.venv311\Scripts\python.exe -m home_credit.phase6 --chunk-size 2048
```

The optional `--config` argument defaults to `configs/default.toml`. Processing
uses the configured data and artifact roots.

1. Read the expected ID sequence from `data/raw/sample_submission.csv`.
   Ignore the template's placeholder target values.
2. Check the ordered test schema and unique positive IDs in
   `data/processed/features_test.parquet`. Compare with the training ID column
   to reject overlap. The inference job never needs training labels.
3. Fetch feature rows through DuckDB in chunks. Apply the same strict
   [feature contract](../src/home_credit/inference/schema.py) used by FastAPI.
   Retain only the ID-to-probability mapping between batches.
4. Require the exact template ID set. Write `SK_ID_CURR,TARGET` with continuous
   probabilities in template order. Read the staged file back, compare every
   ID and probability, check bounds and replace the old CSV only after success.

| Output | Use |
| --- | --- |
| `artifacts/predictions/submission.csv` | Private two-column file for a possible manual Kaggle submission |
| `artifacts/reports/inference.json` | Model and CSV SHA-256 digests, row count and score distribution |

The local run produced 48,744 unique scores, with minimum 0.003552, mean
0.075826 and maximum 0.731699. These describe model outputs. The competition
test set has no local outcome labels. No upload or leaderboard evaluation
was performed.

## Start the local service

The API only needs the Phase 5 report and its selected model bundle. Use
one worker to keep a single in-memory pipeline. Start it from the repository
root with the default configuration.

```powershell
.\.venv311\Scripts\python.exe -m uvicorn home_credit.api.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

The service loads the model once on startup. A missing or incompatible model
prevents startup. Restart the service after replacing a bundle. Stop it with
Ctrl+C. For programmatic configuration, call `create_app(settings)` with a
`Settings` instance.

| Method | Path | Contract |
| --- | --- | --- |
| GET | `/health` | Readiness after model startup |
| GET | `/model` | Model family, digest, probability type, feature names and batch limit |
| POST | `/predict` | One prepared JSON object, one probability |
| POST | `/explain` | Same input with raw probability, base log odds and signed TreeSHAP terms |
| POST | `/predict/batch` | JSON array of 1–128 objects, probabilities in request order |
| GET | `/openapi.json` | Machine-readable schema and response types |
| GET | `/docs` | Interactive documentation |

In a second PowerShell terminal, try the [invented example](../examples/application.json).

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod -Uri "$base/health"
Invoke-RestMethod -Uri "$base/model"
$body = Get-Content -Raw -LiteralPath .\examples\application.json
Invoke-RestMethod -Method Post -Uri "$base/predict" -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri "$base/explain" -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri "$base/predict/batch" -ContentType "application/json" -Body "[$body,$body]"
```

Alternatively open [Swagger UI](http://127.0.0.1:8000/docs), choose
`POST /predict`, select **Try it out**, paste the example JSON and execute.
The verified example returned a raw probability of 0.038086063906887964 with
the local Phase 5 bundle. A retrained model may give another value.

The [Streamlit dashboard](dashboard.md) calls `/explain` once per interaction.
The API uses the same feature order, numeric precision, fitted transforms and
classifier as `/predict`. Native TreeSHAP terms include one-hot columns.
The server checks probability reconstruction within 1e-5 before responding.

### Input contract

Clients must supply all 48 fields from [the feature guide](features.md).
Do not send raw CSV rows, any applicant identifier or `TARGET`. The API does
not fetch histories or reconstruct them from a few financial amounts.
Use JSON `null` for nullable missing values. Zero history counts require
null statistics and recency. A missing key is invalid even when its value
could be null. Supply actual JSON numbers and the contract type `Cash loans`
or `Revolving loans`.

The validator checks finite numeric ranges, share bounds, external score
missingness, employment sentinel handling, history consistency and four
amount ratios. Ratios allow relative tolerance 1e-5 and absolute tolerance
1e-8. Card utilization can lie outside [0, 1]. The caller remains responsible
for historical eligibility and the provenance of the engineered inputs.

HTTP 422 rejects an invalid request or entire invalid batch. Errors include
up to ten locations and types, without echoing submitted values. Run locally
with synthetic examples only. This demonstration has no authentication or
production deployment safeguards. It cannot establish individual fairness
or suitability for real lending.

## Verification

The full-file check compared the CSV with direct pipeline scores for all
48,744 test IDs. A local ephemeral Uvicorn server returned identical scores
for a 32-row batch and three individual checks. Automated integration tests
fit a small synthetic tree pipeline in a temporary directory, reverse template
order, exercise invalid inputs and close their loopback server on exit.
No Kaggle credentials or external network access are required for tests.
