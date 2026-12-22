# CLAUDE.md — Prizma

Adaptive learning platform: one course PDF → lessons shaped for Gardner's 9 intelligences, from Data to Wisdom (DIKW).

**Source of truth:** `docs/CAHIER_DES_CHARGES.md`. Read the relevant section before any task. If a request conflicts with the spec, say so before coding.

## Architecture (do not change without asking)
- 3 FastAPI services: `services/core` (auth, classes, learning), `services/content` (API + worker mode, same image), `services/inference` (ML behind API key).
- Shared library: `libs/prizma-common` (JWT verification, settings, logging, metrics, schemas).
- PostgreSQL: one instance, **one schema per service**; no service reads another's schema.
- Lesson jobs: Postgres `jobs` table with `SELECT … FOR UPDATE SKIP LOCKED`. Airflow (LocalExecutor) is for batch DAGs only.
- SQLite only for the inference prediction log (WAL mode, single replica).
- Caddy is the only entry point.

## Stack
- Python 3.11, **uv workspace** (never pip, Poetry or requirements.txt)
- FastAPI, Pydantic v2 + pydantic-settings, SQLAlchemy 2 (async) + Alembic, httpx (one shared AsyncClient), orjson
- Auth: PyJWT RS256 + JWKS, argon2-cffi; refresh tokens opaque, hashed, rotated, reuse revokes the family
- ML: scikit-learn, LightGBM, onnxruntime (int8). **No PyTorch in any image.**
- Quality: pytest, ruff (line length 100), Pandera for data schemas

## Do not add
Redis, Kafka, RabbitMQ, Celery, a vector database, an API-gateway service, GraphQL, Helm charts, a service mesh. Any new dependency needs a one-line justification in the PR.

## Conventions
- Type hints everywhere; config only through pydantic-settings and env vars; never hard-code secrets.
- Every feature ships with tests; auth and security paths need negative tests.
- Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`), small and focused.
- Each service: `src/<package>/` layout, `tests/`, its own `pyproject.toml`, `Dockerfile` (multi-stage, uv, `python:3.11-slim`, one Uvicorn worker), `/health` and `/metrics`.

## Commands
```bash
uv sync                                   # install workspace
uv run ruff check . && uv run ruff format --check .
uv run pytest
docker compose -f infra/compose/docker-compose.yml --profile app up -d --build
```

## Workflow
1. Plan first, wait for approval on multi-file work.
2. Build one MVP week at a time (spec section 10); stop at its exit gate.
3. Run lint + tests before every commit; never commit `.env`, keys, data or model files.
4. End each task with: what was built, how it was verified, what is next.
