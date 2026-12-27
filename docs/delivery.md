# Docker and continuous integration

The deployment target is Docker Compose with Linux x86-64 containers on a
local machine. The two services use the same Python 3.11 image. Only the API
loads a model. Training, submission export and MLflow tracking stay outside
the serving stack. Run all commands from the repository root.

## Build and test

Docker needs network access to obtain the base image, Debian packages and
Python wheels. The image pins a Python image digest, the Bookworm
[OpenMP runtime](https://packages.debian.org/bookworm/libgomp1) and Python
package versions. Linux x86-64 uses the
[XGBoost CPU wheel](https://pypi.org/project/xgboost-cpu/3.1.3/).
Windows keeps the original XGBoost distribution. Both expose the same Python
import. Refresh the image digest and system package pin together when
updating the base, then rebuild and rerun the tests.

```powershell
docker compose config --quiet
docker compose build api
docker run --rm --network none -v "${PWD}/tests:/app/tests:ro" home-credit-risk:local python -m unittest discover -s tests -v
```

The test mount supplies only invented fixtures and test code. Loopback
remains available to the temporary Uvicorn tests. No model or Kaggle
credential is part of the build context. The image runs as UID 10001.

## Synthetic demo without Kaggle

For a fresh clone, use the [Windows setup](../README.md#run-on-windows)
and the image built above. Create a unique directory for this session
and point Compose at its temporary model and reports.

```powershell
$demo = Join-Path $env:TEMP ("home-credit-" + [guid]::NewGuid().ToString("N"))
.\.venv311\Scripts\python.exe -m tests.integration.serving_fixture $demo
$env:HC_ARTIFACTS = Join-Path $demo "artifacts"
docker compose up --no-build --pull never --wait --wait-timeout 120
```

This fixture fits five LightGBM trees on repeated invented examples.
Its only purpose is to exercise the software. The displayed probabilities
have no empirical interpretation. The evaluation tab deliberately has no
holdout metrics for this fixture. The generator refuses to overwrite an
existing directory. The choice of artifact root affects Compose only.

## Run with the trained model

After the [full pipeline](../README.md#reproduce-the-measured-pipeline),
stop any existing demo and open a fresh PowerShell session with
`HC_ARTIFACTS` unset. Compose expects the following trusted local files.

| Host path under `artifacts/` | Consumer |
| --- | --- |
| `models/phase5/` containing the winning joblib bundle | API |
| `reports/phase5.json` | API and dashboard |
| `reports/inference.json` | Dashboard |

All mounts are read-only and missing sources cause startup to fail.
Recreate the services after replacing a bundle or report. Only load models
that you produced and trust. Local joblib files can execute code when loaded.

```powershell
docker compose up --no-build --pull never --wait --wait-timeout 120
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
Get-Content -Raw tests/integration/check_services.py | docker compose exec -T dashboard python -
```

Open [Streamlit](http://127.0.0.1:8501) and [FastAPI](http://127.0.0.1:8000/docs).
The API starts first. Its health check requires successful model loading.
The dashboard waits for this check, then reaches `api:8000` using Compose
service discovery. Both host ports bind to loopback. Native Windows runs use
`127.0.0.1:8000` directly. Avoid running native services on the same ports.

For startup errors inspect `docker compose logs --tail 80`, check the paths
and confirm that Docker Desktop can share the selected directory. Shut down
the local stack after either demonstration.

```powershell
docker compose down
Remove-Item Env:HC_ARTIFACTS -ErrorAction SilentlyContinue
```

Shutdown leaves the original data, reports and any temporary demo files intact.

## GitHub Actions

The [workflow](../.github/workflows/ci.yml) runs on pushes, pull requests
and manual dispatch. The token grants read access to repository contents.
The [checkout](https://github.com/actions/checkout) and
[Python setup](https://github.com/actions/setup-python) actions are pinned
to commit identifiers. It requires no Kaggle secrets or external tracker.

| Job | Verification |
| --- | --- |
| Windows | Install the project and pinned Ruff, check dependencies, lint and formatting, then run all synthetic tests |
| Linux | Validate Compose, build once, mount tests read-only, run the suite with external networking disabled and generate isolated artifacts in the runner workspace |
| Linux service smoke test | Wait for both health checks, call the host endpoints and run Streamlit AppTest from the dashboard container against the API. Check the displayed probability and model digest. Always tear down the stack |

Installation and image building need network access. The synthetic suite
does not depend on external data. The workflow neither publishes an image
nor uploads models, predictions or reports. A local configuration check
does not demonstrate a successful hosted run. See the [verification record](../PROJECT_STATUS.md).
