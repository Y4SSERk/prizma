# syntax=docker/dockerfile:1.7
# Airflow for the batch DAGs (ml profile). Build from the repo root.
# Two environments: Airflow pins hundreds of packages in its own constraints file, so it cannot
# share the workspace lock. The DAG tasks run in the second one, built from uv.lock.
FROM ghcr.io/astral-sh/uv:0.12 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
ARG AIRFLOW_VERSION=3.4.1
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/airflow/.venv && \
    uv pip install --python /opt/airflow/.venv/bin/python \
        "apache-airflow==${AIRFLOW_VERSION}" apache-airflow-providers-standard psycopg2-binary asyncpg \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.11.txt"
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs/prizma-common/pyproject.toml libs/prizma-common/
COPY services/core/pyproject.toml services/core/
COPY services/content/pyproject.toml services/content/
COPY services/inference/pyproject.toml services/inference/
COPY ml/pyproject.toml ml/
COPY infra/mlflow/pyproject.toml infra/mlflow/
ENV UV_PROJECT_ENVIRONMENT=/opt/prizma/.venv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package prizma-ml --extra monitoring
# Our code is a small layer of its own, so a change to it does not rewrite 1.5 GB of packages.
RUN echo /opt/prizma/src > /opt/prizma/.venv/lib/python3.11/site-packages/prizma.pth

FROM python:3.11-slim
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 10001 --create-home app
COPY --from=builder --chown=app /opt/airflow/.venv /opt/airflow/.venv
COPY --from=builder /opt/prizma/.venv /opt/prizma/.venv
COPY libs/prizma-common/src services/content/src services/inference/src ml/src /opt/prizma/src/
COPY infra/airflow/start.py /opt/airflow/start.py
ARG GIT_SHA=unknown
ENV PATH=/opt/airflow/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    GIT_SHA=$GIT_SHA PRIZMA_ML_ROOT=/opt/prizma/ml \
    AIRFLOW_HOME=/home/app/airflow \
    AIRFLOW__CORE__EXECUTOR=LocalExecutor \
    AIRFLOW__CORE__PARALLELISM=2 \
    AIRFLOW__CORE__LOAD_EXAMPLES=false \
    AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=false \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/dags \
    AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=true \
    AIRFLOW__CORE__EXECUTION_API_SERVER_URL=http://127.0.0.1:8080/execution/ \
    AIRFLOW__API__WORKERS=1 \
    AIRFLOW__DAG_PROCESSOR__PARSING_PROCESSES=1 \
    AIRFLOW__DAG_PROCESSOR__REFRESH_INTERVAL=60 \
    AIRFLOW__DATABASE__SQL_ALCHEMY_POOL_SIZE=3 \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
WORKDIR /opt/airflow
USER app
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=8 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/api/v2/version', timeout=4)"]
CMD ["python", "start.py"]
