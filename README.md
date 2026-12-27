# Home Credit Risk Prediction

How well can a model rank the risk of repayment difficulties using only
information available at application time? This project takes the
[Home Credit Default Risk dataset](https://www.kaggle.com/c/home-credit-default-risk/data)
from relational CSVs to a local prediction API and an interactive simulator.

**307,511 labeled applications · 48 predictors · 0.77337 validation ROC-AUC**

[Run the tests](#run-on-windows) · [Explore the dashboard](#explore-synthetic-applications) ·
[Architecture](docs/architecture.md) · [Docker and CI](docs/delivery.md) ·
[Verification record](PROJECT_STATUS.md)

```mermaid
flowchart LR
    A["Application and history CSVs"] --> B["DuckDB + Pandera<br/>Typed Parquet"]
    B --> C["Time filters and aggregates<br/>One row per applicant"]
    C --> D["Labeled development rows<br/>Three fixed folds"]
    D --> E["Model selection<br/>Optuna + MLflow"]
    E --> F["Fitted pipeline"]
    F --> G["FastAPI + TreeSHAP"]
    G --> H["Streamlit simulator"]
    C --> I["Unlabeled test features"]
    I --> J["Local submission"]
    F --> J
```

## Results and model choice

The positive class accounts for 24,825 of 307,511 training applications
(8.07%). A fixed stratified split reserves 61,503 applications for validation.
Every model uses the same three folds within the remaining 246,008 applications.
Preprocessing is fitted inside each training fold.

The first score is mean development ROC-AUC. All other columns describe the
same validation split. AP is average precision, the project's PR-AUC measure.
Precision, recall and F1 use a fixed 0.50 threshold on raw probabilities.
Lower Brier scores indicate lower squared probability error.

| Model | CV ROC-AUC | ROC-AUC | AP | Precision | Recall | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (prior) | 0.50000 | 0.50000 | 0.08073 | 0.00000 | 0.00000 | 0.00000 | 0.07421 |
| Logistic regression | 0.75202 | 0.75549 | 0.24103 | 0.59494 | 0.01893 | 0.03670 | 0.06793 |
| LightGBM | 0.76752 | 0.77216 | 0.26299 | 0.56746 | 0.02880 | 0.05482 | 0.06681 |
| XGBoost | 0.76567 | 0.76981 | 0.26355 | 0.59574 | 0.02256 | 0.04347 | 0.06690 |
| **LightGBM tuned** | 0.76905 | 0.77337 | 0.26438 | 0.57586 | 0.03364 | 0.06356 | 0.06672 |
| XGBoost tuned | 0.76833 | 0.77343 | 0.26607 | 0.56902 | 0.03404 | 0.06423 | 0.06670 |

**Why LightGBM?** It won on development ROC-AUC. XGBoost scored slightly
higher on the holdout. Switching after seeing that result would make the
holdout part of model selection. Each tree family had just four trials,
including its baseline. The small differences do not establish superiority.

**Why report recall?** At 0.50 the selected model identifies only 3.36%
of positives. In a separate experiment on sigmoid-calibrated LightGBM
scores, lowering the cutoff from 0.50 to 0.153879 increased recall from
2.94% to 44.13% and false positives from 110 to 6,177. Calibration slightly
increased Brier error. The API returns raw probabilities without decisions.

The [benchmark](docs/benchmark.md) and [tuning report](docs/tuning.md)
document the measured runs. The validation split was inspected more than
once. The 48,744 Kaggle test applications have no labels here. There is
no leaderboard score or independent performance claim.

## Run on Windows

From the repository root in PowerShell, install Python 3.11 dependencies
and run the synthetic suite. Only package installation needs internet access.

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -c constraints.txt -e .
.\.venv311\Scripts\python.exe -m pip check
.\.venv311\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use invented CSV fixtures, generated histories, temporary models,
local SQLite tracking and loopback HTTP. They exercise validation failures,
fold isolation, batch scoring and dashboard interactions without Kaggle
files, credentials or a running server. Synthetic results are for testing only.

## Reproduce the measured pipeline

Place the ten authorized [source CSVs](docs/data-audit.md#inputs-and-grain)
in `data/raw/`. No command downloads or uploads competition data.
Run each step after the previous one succeeds. The [default settings](configs/default.toml)
use seed 42, two DuckDB threads and a 512 MB DuckDB memory limit.
The memory limit does not cover the whole Python process.

```powershell
.\.venv311\Scripts\python.exe -m home_credit.phase2
.\.venv311\Scripts\python.exe -m home_credit.phase3
.\.venv311\Scripts\python.exe -m home_credit.phase4
.\.venv311\Scripts\python.exe -m home_credit.phase5 --trials 4
.\.venv311\Scripts\python.exe -m home_credit.phase6
```

| Step | Engineering choice | Local outputs |
| --- | --- | --- |
| [Audit](docs/data-audit.md) | DuckDB parses explicit types. Pandera checks projected application fields | Eight Parquet tables, quality JSON and EDA HTML |
| [Features](docs/features.md) | Filter historical dates and aggregate before each join. Check unique IDs, row count and exact key sets | Separate training, label and test Parquet files |
| [Benchmark](docs/benchmark.md) | Reuse stratified partitions and scikit-learn pipelines | Split manifest, four models and benchmark report |
| [Experiments](docs/tuning.md) | Optuna tunes on development folds. MLflow records local trials. SHAP explains the winner | Two fitted bundles, tracking database and comparison reports |
| [Inference](docs/inference.md) | Validate batches and match submission IDs in template order | `artifacts/predictions/submission.csv` and `artifacts/reports/inference.json` |

Keep datasets, models, predictions, credentials and experiment files local.
The Git and Docker build exclusions are independent. Load only trusted
model bundles. Serialization can execute code.

## Explore synthetic applications

After training and batch inference, run the API in one PowerShell terminal.

```powershell
.\.venv311\Scripts\python.exe -m uvicorn home_credit.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

In a second terminal, check the [invented request](examples/application.json)
and start Streamlit.

```powershell
$body = Get-Content -Raw -LiteralPath .\examples\application.json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/explain" -ContentType "application/json" -Body $body
.\.venv311\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open [the dashboard](http://127.0.0.1:8501) or [API documentation](http://127.0.0.1:8000/docs).
Switch between the three synthetic histories. Change the credit amount
and inspect the dependent ratios and signed TreeSHAP terms. The [dashboard
guide](docs/dashboard.md) explains why missing values can affect a prediction.
Stop both processes with Ctrl+C.

## Docker and continuous integration

With Docker running Linux containers and the trusted local artifacts in
place, use the same services through Compose.

```powershell
docker compose build api
docker compose up --no-build --pull never --wait
docker compose down
```

Run the last command after exploring the dashboard. For a clean clone, see
[the isolated synthetic demo](docs/delivery.md#synthetic-demo-without-kaggle).
The [workflow](.github/workflows/ci.yml) defines Windows checks and a Linux
image build, runs the container tests with external networking disabled,
and exercises both services using temporary fixtures. See the [verification
record](PROJECT_STATUS.md) for what has actually run.

## Limitations and responsible use

- Historical selection and unequal access to credit may influence external
  scores and missing histories. Monthly bureau coverage is 29.93% in training
  and 86.68% in test, a concrete distribution shift.
- A random split cannot establish future performance. SHAP contributions
  describe the fitted model and do not establish causal effects or fairness.
- This educational project is unsuitable for real credit decisions.
  Independent temporal validation, subgroup error and calibration analysis,
  cost review, monitoring and appropriate governance would be required.
  The local services have no authentication. Use only invented inputs.
