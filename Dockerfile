FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    GIT_PYTHON_REFRESH=quiet

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1=12.2.0-14+deb12u1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
COPY pyproject.toml constraints.txt README.md ./
COPY src/home_credit/ ./src/home_credit/
RUN python -m pip install --no-cache-dir --only-binary=:all: -c constraints.txt . \
    && python -m pip check

COPY configs/default.toml ./configs/
COPY examples/application.json ./examples/
COPY .streamlit/config.toml ./.streamlit/
COPY dashboard/app.py dashboard/style.css ./dashboard/

USER 10001
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "home_credit.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
