# syntax=docker/dockerfile:1.7
# Build from the repo root: docker build -f services/content/Dockerfile .
FROM ghcr.io/astral-sh/uv:0.12 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
# 1) Third-party dependencies only (cached layer while the lock file is unchanged).
COPY pyproject.toml uv.lock ./
COPY libs/prizma-common/pyproject.toml libs/prizma-common/
COPY services/core/pyproject.toml services/core/
COPY services/content/pyproject.toml services/content/
COPY services/inference/pyproject.toml services/inference/
COPY ml/pyproject.toml ml/
COPY infra/mlflow/pyproject.toml infra/mlflow/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package content-service
# 2) Our code, installed non-editable so the runtime stage needs only the venv.
COPY libs/prizma-common libs/prizma-common
COPY services/content services/content
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package content-service

FROM python:3.11-slim AS runtime
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
# Reads scanned pages; English only, its data comes with the package.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=builder /app/.venv /app/.venv
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# The API applies the content schema migrations; content-worker overrides CMD.
# 130 s: longer than Caddy keeps an idle connection, or it may send a request into a closing one.
CMD ["sh", "-c", "python -m content_service.migrate && exec uvicorn content_service.main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 130 --timeout-graceful-shutdown 5"]
