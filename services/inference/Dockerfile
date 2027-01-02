# syntax=docker/dockerfile:1.7
# Build from the repo root: docker build -f services/inference/Dockerfile .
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
    uv sync --frozen --no-dev --no-install-workspace --package inference-service
# 2) Our code, installed non-editable so the runtime stage needs only the venv.
COPY libs/prizma-common libs/prizma-common
COPY services/inference services/inference
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package inference-service

# Pretrained int8 models, pinned and checksummed (same files as scripts/fetch_models.py).
# 555, not 444: the mode also applies to the directories, which `app` must be able to enter.
FROM scratch AS models
ADD --chmod=555 --checksum=sha256:b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21 https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx /embedder/
ADD --chmod=555 --checksum=sha256:be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037 https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json /embedder/
ADD --chmod=555 --checksum=sha256:44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7 https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/onnx/model_quint8_avx2.onnx /nli/
ADD --chmod=555 --checksum=sha256:82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6 https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/tokenizer.json /nli/

FROM python:3.11-slim AS runtime
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRETRAINED_DIR=/models \
    DATA_DIR=/data
RUN useradd --system --uid 10001 --no-create-home app && mkdir /data && chown app /data
COPY --from=models / /models/
COPY --from=builder /app/.venv /app/.venv
WORKDIR /app
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# 130 s: longer than Caddy keeps an idle connection, or it may send a request into a closing one.
CMD ["uvicorn", "inference_service.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*", "--timeout-keep-alive", "130"]
