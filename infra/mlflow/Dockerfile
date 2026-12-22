# syntax=docker/dockerfile:1.7
# MLflow tracking server + registry (ml profile). Build from the repo root.
FROM ghcr.io/astral-sh/uv:0.12 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs/prizma-common/pyproject.toml libs/prizma-common/
COPY services/core/pyproject.toml services/core/
COPY services/content/pyproject.toml services/content/
COPY services/inference/pyproject.toml services/inference/
COPY ml/pyproject.toml ml/
COPY infra/mlflow/pyproject.toml infra/mlflow/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package prizma-mlflow-server

FROM python:3.11-slim
# Job execution (GenAI scorers) would start 9 more processes, about 1.3 GB, for nothing here.
ENV PATH=/app/.venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false MLFLOW_DISABLE_TELEMETRY=true
RUN useradd --system --uid 10001 --no-create-home app && mkdir /mlartifacts && chown app /mlartifacts
COPY --from=builder /app/.venv /app/.venv
COPY infra/mlflow/start.py /app/start.py
WORKDIR /app
USER app
VOLUME /mlartifacts
EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=10 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:5000/health', timeout=2)"]
CMD ["python", "start.py"]
