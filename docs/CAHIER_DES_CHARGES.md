# Prizma — Cahier des charges

Yasser KHATTACH · December 2026

## 1. Context and objectives

Prizma (final optimized version) runs as 3 FastAPI microservices on CPU only, uses about 1.4 GB of RAM day to day, and generates content only when a learner reaches it. The MVP takes 9 weeks with every technical requirement included; the full version adds 6 weeks.

**Product.** Prizma turns a course PDF into learning material shaped for Gardner’s 9 intelligences and walks the learner up the DIKW ladder (Data → Information → Knowledge → Wisdom). Two modes:

- **Classroom**: a teacher creates a class and shares a code or QR; students join, take the MI test, and get adapted resources and exams.
- **Solo**: a learner uploads their own PDFs and gets a personal path, quizzes and spaced reviews.

**Objectives**

| # | Objective | Target |
| --- | --- | --- |
| O1 | Highest output quality | ≥ 95% of generated sections pass the NLI faithfulness check; golden-set score never drops between releases |
| O2 | Highest speed | First formats readable < 60 s after upload of a 30-page PDF; API p95 < 200 ms |
| O3 | Lowest consumption | Day-to-day stack ≤ 1.5 GB RAM, CPU only; ≤ 35k LLM tokens per 30-page lesson |
| O4 | Real learning | Mastery gain per concept between first quiz and exam |
| O5 | Production-grade MLOps and security | Every model versioned, tested against a baseline, monitored for drift; JWT + API keys |

**Design principles**

- Generate less, reuse more: top 3 intelligences only, per group in Classroom, levels on demand, everything cached.
- The LLM creates content; small CPU models make every repeated decision.
- Heavy tools run only when needed (Compose profiles).
- Intelligences are a personalization layer; learning is measured through mastery and exam results.

**Out of scope:** mobile apps, payments, live video, LMS integrations, fine-tuning an LLM, a vector database.

## 2. Actors and functional requirements

Three human roles and one machine role; every request carries a JWT role claim or an API key.

| Actor | Auth | Can do |
| --- | --- | --- |
| Teacher | JWT, role `teacher` | Create class, share code/QR, upload course PDF, publish exam, view class analytics |
| Student | JWT, role `student` | Join class, take MI test, learn adapted lessons, take quiz/exam, track progress, upload own PDF (Solo) |
| Admin | JWT, role `admin` | Manage users and API keys, promote/rollback models |
| Service client | API key (`X-API-Key`) | Call the prediction endpoints of inference-service |

**Functional requirements**

| ID | Requirement | Service | MVP |
| --- | --- | --- | --- |
| F01 | Sign up, log in, refresh, log out (JWT) | core | Yes |
| F02 | Create class, generate join code + QR | core | Yes |
| F03 | Join class by code | core | Yes |
| F04 | MI test: 36 Likert items (4 per intelligence), weighted profile of 9 scores | core | Yes |
| F05 | Upload PDF (≤ 50 MB, ≤ 600 pages), parse and chunk | content | Yes |
| F06 | Extract concepts + prerequisites (1 batched LLM call per group of chunks) | content | Yes |
| F07 | Tag each chunk with a DIKW level (classic ML) | inference | Yes |
| F08 | Route the top 3 intelligences of a learner or class | content | Yes |
| F09 | Generate formats level by level: Data + Information at upload, Knowledge and Wisdom when the learner reaches them | content | Yes |
| F10 | Faithfulness check on factual sentences (NLI), max 2 retries | inference | Yes |
| F11 | Quiz with QCM per DIKW level | content | Yes |
| F12 | Auto-grade QCM | core | Yes |
| F13 | Knowledge tracing: mastery probability per student per concept | inference | Yes |
| F14 | Next step: remediate (< 0.6), review, or advance (≥ 0.85) | core | Yes |
| F15 | Spaced reviews (Leitner in MVP, half-life regression in full) | core + inference | Partial |
| F16 | Grade open answers (embeddings + LogReg) | inference | No |
| F17 | Class groups by profile (GMM, k ≤ 3); generate per group | inference + content | No |
| F18 | Teacher dashboard: profiles, groups, mastery per concept | core | No |
| F19 | Exams with deadline, published to a class | core | No (quiz only) |
| F20 | Remediation: re-explain a concept in the next-best format | content | No |
| F21 | MI test validation (EFA/CFA, Cronbach’s α) | offline pipeline | Partial (α only) |

**Business rules**

- Every DIKW level can be read at any time and is generated when first opened. Knowledge and Wisdom are marked “not ready yet”, and their quizzes stay closed, until the learner has mastery ≥ 0.85 on every level before them.
- Classroom generates content once per group (Classroom-lite in MVP: once per class), never per student.
- A generated format is cached by `(chunk_hash, intelligence, dikw_level, prompt_version)`; near-duplicate chunks (cosine ≥ 0.97) reuse the cached output.

## 3. Non-functional requirements and resource budget

The app runs in about 1.4 GB of RAM; MLflow, Airflow and monitoring start only when needed, so the full stack peaks at about 3.8 GB on a 4 vCPU, 8 GB laptop with no GPU.

| Area | Target |
| --- | --- |
| API latency (CRUD, grading, routing) | p95 < 200 ms |
| Inference latency (DIKW tag, KT, grading) | p95 < 100 ms per request; batch of 32 chunks < 500 ms |
| Time to first content (30-page PDF) | Data + Information formats readable < 60 s; a deeper level < 20 s when opened |
| LLM cost | ≤ 35k tokens per 30-page lesson (levels on demand + prompt caching) |
| Availability (local/kind) | Restart on failure; liveness + readiness probes |
| Security | JWT RS256, hashed API keys, OWASP API Top 10 checklist, no secrets in Git |
| Privacy | Minimal student data; deleting an account removes all rows |
| Reproducibility | Every model traceable to Git SHA + DVC data hash + MLflow run; one `uv.lock` |

**Resource budget by Docker Compose profile**

| Profile | Container | RAM limit | When it runs |
| --- | --- | --- | --- |
| `app` | caddy (proxy + HTTPS + React build) | 96 MB | Always |
| `app` | core-service | 256 MB | Always |
| `app` | content-service (API mode) | 384 MB | Always |
| `app` | content-worker (same image, worker mode) | 512 MB | Always |
| `app` | inference-service (onnxruntime, int8) | 448 MB | Always |
| `app` | postgres (one schema per service) | 256 MB | Always |
|  | **`app` total** | **≈ 1.9 GB allowed, about 0.8 GB used** | Day-to-day use and demos |
| `ml` | mlflow + airflow (API server, scheduler, DAG processor; LocalExecutor) | 2 GB (estimate, to be measured in week 7) | Training, nightly retrain, drift checks |
| `monitoring` | prometheus (7-day retention) + grafana | 352 MB | Drift demo, load tests, final presentation |
|  | **All profiles** | **≈ 4.3 GB allowed** | Peak |

**Why lesson jobs don’t need Airflow:** content-worker pulls jobs from a Postgres table with `SELECT … FOR UPDATE SKIP LOCKED`. No broker, no scheduling delay, and the job survives restarts. Airflow is kept for batch DAGs only (retrain, drift, delayed labels), with the LocalExecutor so it needs no Celery or Redis.

## 4. Microservices architecture

Three services split by data ownership, plus a worker that runs the same image as content-service. No message broker, no Redis, no separate gateway service: Postgres carries the job queue and the cache, Caddy carries routing and the frontend.

```mermaid
flowchart TD
    B[Browser · React SPA] --> C[Caddy · HTTPS · rate limit · /api routing]
    C --> CORE[core-service<br/>JWT RS256 + JWKS · classes · MI test · grading · mastery]
    C --> CONTENT[content-service<br/>PDF upload · top-3 routing · format cache · job queue]
    CONTENT -->|jobs table| W[content-worker<br/>same image · LangGraph]
    W -->|4 LLM nodes| LLM[(LLM API · external)]
    W -->|API key| INF[inference-service<br/>onnxruntime int8 · scikit-learn · LightGBM]
    CORE -->|API key| INF
    W --> PG[(PostgreSQL<br/>schema per service · jobs · cache · embeddings)]
    INF --> SQ[(SQLite<br/>predictions + model version)]
    INF -. loads @champion .-> MLF[MLflow · profile ml]
    AF[Airflow · profile ml] -. DAG state .-> PG
    PR[Prometheus + Grafana · profile monitoring]
```

Every service verifies JWTs locally with the core-service public key (JWKS).

The browser only talks to Caddy; LLM and ML work never runs inside a request-facing API.

| Service | Owns (Postgres schema) | Main endpoints | Stack |
| --- | --- | --- | --- |
| core-service | users, refresh tokens, classes, memberships, API keys, MI profiles, attempts, mastery, reviews, exams | `/auth/*`, `/.well-known/jwks.json`, `/classes/*`, `/mi-test`, `/attempts`, `/progress`, `/reviews` | FastAPI, SQLAlchemy, argon2, PyJWT, LangGraph (assessment graph) |
| content-service (API) | courses, chunks + embeddings, concepts, generated formats (cache), quizzes, jobs | `/courses`, `/lessons/{id}`, `/lessons/{id}/levels/{level}`, `/jobs/{id}` | FastAPI |
| content-worker | none (writes to content schema) | Pulls the `jobs` table | Same image; LangGraph lesson graph, PyMuPDF, LLM SDK |
| inference-service | SQLite prediction log | `/predict/dikw`, `/predict/mastery`, `/predict/grade`, `/predict/nli`, `/predict/groups`, `/predict/review`, `/embed` | FastAPI, onnxruntime, scikit-learn, LightGBM, MLflow client |

**Communication rules**

- Synchronous REST with `orjson`; every internal call has a 2 s timeout and 1 retry; one shared `httpx.AsyncClient` per service (connection reuse).
- No service reads another service’s schema; data crosses boundaries through APIs only.
- Lesson jobs are async: `POST /courses` writes a job row → worker picks it up → client polls `/jobs/{id}` (SSE in the full version).
- Shared library `prizma-common` (uv workspace member): JWT verification, settings, logging, Prometheus middleware, Pandera schemas.

**Repository layout (uv workspace monorepo)**

```
prizma/
  pyproject.toml  uv.lock            # workspace root, one lock file
  services/core  services/content  services/inference
  libs/prizma-common  frontend/
  ml/   (dvc.yaml, params.yaml, training code)
  dags/  (Airflow batch DAGs)
  infra/compose  infra/k8s (kustomize)  infra/terraform
  .github/workflows/
```

## 5. Security: JWT and API keys

Users authenticate with short-lived RS256 JWTs that each service verifies locally in about 0.1 ms, with no auth call per request; machines use hashed, scoped API keys.

**JWT design**

| Item | Choice | Why |
| --- | --- | --- |
| Algorithm | RS256; private key only in core-service | Other services verify with the public key and cannot forge tokens |
| Access token | 15 min, kept in memory by the SPA | Small blast radius if stolen |
| Refresh token | 7 days, opaque, httpOnly + Secure + SameSite=Strict cookie, stored hashed | Not readable by JavaScript |
| Rotation | New refresh token on every refresh; reuse of an old one revokes the whole family | Detects token theft |
| Claims | `iss`, `aud`, `sub`, `role`, `iat`, `exp`, `jti` | Minimal; class membership is checked in the DB, never trusted from the token |
| Key distribution | `/.well-known/jwks.json`, `kid` header, keys cached 10 min | Key rotation without redeploys |
| Logout | Revoke the refresh family; access token expires within 15 min | No blacklist store needed |

**Authorization**

- Role check through a FastAPI dependency in `prizma-common`: `require_role("teacher")`.
- Ownership check in each service: a teacher reads only their classes; a student reads only their own attempts and profile (prevents BOLA, OWASP API #1).

**API keys (prediction endpoints)**

- Format `pk_<env>_<random 32 bytes>`; only the SHA-256 hash is stored, with scopes (`predict:read`, `models:admin`) and an expiry.
- inference-service accepts only `X-API-Key`, checked against an in-memory set refreshed every 60 s, never a user JWT.
- One key per caller (core-service, content-worker) plus one admin key for promote/rollback.

**Other controls**

- Passwords hashed with argon2id; 5 wrong passwords per minute per account (core); at Caddy, 60 logins per minute and 60 sign-ups per 10 minutes per IP, so that a class can share one address.
- PDF upload: MIME + magic-byte check, 50 MB cap, parsed in the worker only. Caller and size are checked before the file is received.
- Secrets: `.env` locally (git-ignored), Kubernetes Secrets created by Terraform in kind, GitHub Actions secrets in CI.
- Prompt injection: PDF text goes to the LLM as delimited data; output is checked by NLI before it is shown.
- Tests: expired token, wrong audience, wrong role, other user’s resource, reused refresh token, missing/revoked API key.

## 6. Tech stack ranked by importance

28 technologies, each with one job; every tool from the brief is present, with uv replacing Poetry + venv and Airflow replacing the brief’s workflow orchestrator. The bottom three are in for the brief, not because Prizma needs them at this scale, so they get minimal setups and stay off the critical path.

| Rank | Tech | Goal in Prizma | Score | In brief |
| --- | --- | --- | --- | --- |
| 1 | Python 3.11 | Language for all services, ML and pipelines | 10/10 | Yes |
| 2 | FastAPI | APIs for the 3 services + prediction endpoints | 10/10 | Yes |
| 3 | LLM API | Generates adapted formats, extracts concepts, builds quizzes: the core product value | 10/10 | No |
| 4 | Git + GitHub | Version control, PRs, branch protection | 10/10 | Yes |
| 5 | PostgreSQL | Domain data, job queue, format cache, embeddings, MLflow + Airflow storage | 9/10 | No |
| 6 | JWT (PyJWT, RS256) | Stateless auth with roles, verified inside each service | 9/10 | Yes (your requirement) |
| 7 | scikit-learn | DIKW tagger, grader, GMM, baselines | 9/10 | Yes |
| 8 | Docker | Slim multi-stage images for every service | 9/10 | Yes |
| 9 | pytest | Unit, API, auth and model-gate tests | 9/10 | Yes |
| 10 | MLflow (tracking + registry) | Experiment history, `@champion` promotion and rollback | 8/10 | Yes |
| 11 | ONNX Runtime | Fast, light int8 CPU inference for embeddings + NLI, no PyTorch | 8/10 | No |
| 12 | Docker Compose | Whole stack locally, with `app` / `ml` / `monitoring` profiles | 8/10 | Yes |
| 13 | uv + Bash | Python versions, virtual envs, workspace + one lock file, fast CI and Docker builds; scripts for train, promote, rollback, drift | 8/10 | Yes (replaces Poetry + venv) |
| 14 | GitHub Actions | Lint, tests, data checks, image builds, kind smoke test | 8/10 | Yes |
| 15 | LangGraph | Lesson and assessment graphs: parallel generation, retries, shared state | 7/10 | No |
| 16 | LightGBM | Knowledge tracing model | 7/10 | No |
| 17 | Pandas | Feature building, dataset preparation | 7/10 | Yes |
| 18 | Pandera | Schema checks on training data, inputs and the prediction log | 7/10 | Yes |
| 19 | DVC (local remote) | Dataset versions + reproducible training pipeline | 7/10 | Yes |
| 20 | Evidently + custom stat checks | Data and prediction drift (PSI, KS, χ²) | 7/10 | Yes |
| 21 | Prometheus + Grafana | Service metrics, model latency, token cost, drift alerts | 7/10 | Yes |
| 22 | React + Vite | Fast static frontend (7 screens) | 7/10 | No |
| 23 | Airflow (LocalExecutor) | Batch DAGs only: retrain, drift checks, delayed-label evaluation | 6/10 | No (replaces the brief’s orchestrator) |
| 24 | SQLite | Prediction log with model version | 6/10 | Yes |
| 25 | Caddy | Reverse proxy, HTTPS, rate limiting, serves the frontend | 6/10 | No |
| 26 | Terraform | Creates the kind cluster, namespaces, secrets as code | 4/10 | Yes |
| 27 | Kubernetes (kind) | Deployment target in CI and for the demo | 4/10 | Yes |
| 28 | Feast | Learner features for knowledge tracing (optional extra path) | 3/10 | Yes (optional) |

**Mechanisms required by the brief**

| Mechanism | Implementation |
| --- | --- |
| SQLite stores predictions + model version | `predictions(id, ts, model_name, model_version, input_hash, features_json, prediction, latency_ms, label NULL)`, WAL mode |
| API key protects predictions | `X-API-Key`, hashed, scoped (section 5) |
| Simple baseline model | Every task has a baseline logged in the same MLflow run (section 7) |
| Train / validation / test split | Fixed seed, grouped or time-aware, test set frozen in DVC (section 7) |
| Explicit promotion + rollback | `make promote` with gates; `make rollback` moves `@champion` back to `@previous` |
| Drift simulation + delayed evaluation | `make simulate-drift`; Airflow DAG joins late labels onto the SQLite log (section 8) |

**Note on uv:** the brief names “venv and Poetry”. uv creates and manages the venv and replaces Poetry’s lock file; `pyproject.toml` stays in the standard PEP 621 format, which Poetry 2 also reads.

## 7. ML models and MLOps lifecycle

Six trained classic models and two pretrained int8 ONNX models cover every repeated decision; a trained model goes live only if it beats its baseline and the current champion.

**Trained models**

| Task | Model | Baseline | Data | Split | Metric | MVP |
| --- | --- | --- | --- | --- | --- | --- |
| DIKW tagging | Embeddings + Logistic Regression | Keyword rules / majority class | 300 chunks pre-labelled by the LLM, checked by hand (+300 only if Macro-F1 < 0.75) | Stratified 70/15/15, grouped by PDF | Macro-F1 | Yes |
| Knowledge tracing | Best-LR features + LightGBM (vs Logistic Regression) | Per-concept historical accuracy | ASSISTments 2009 + Prizma attempts | By student, then by time | AUC, log-loss | Yes |
| Open-answer grading | Embeddings + Logistic Regression | TF-IDF cosine to reference answer | ASAP-SAS + Prizma answers | By question | Quadratic weighted kappa | No |
| Review timing | Half-life regression | Fixed Leitner intervals (1, 3, 7, 14 days) | Duolingo HLR dataset | By time | MAE on recall | No (Leitner runs) |
| Class groups | GMM, k from 1 to 3 by BIC | One group (class average) | Class MI profiles | n/a | BIC, silhouette | No |
| MI test validation | EFA → CFA, Cronbach’s α | n/a | Pilot responses (n ≥ 200) | n/a | α ≥ 0.7, CFI ≥ 0.90 | α only |

**Pretrained models (no training, both in the MVP)**

| Model | Use | Optimization |
| --- | --- | --- |
| Small sentence-transformer (384 dimensions) | Embeddings for tagger, grader, near-duplicate cache | ONNX int8, computed once per chunk, stored in Postgres |
| Small NLI cross-encoder | Faithfulness of generated text vs the PDF | ONNX int8, factual sentences only, batched |

**Lifecycle (same for every trained model)**

1. `uv run dvc repro`: prepare → Pandera validation → split (fixed seed) → train baseline + candidates → evaluate on validation.
2. MLflow run logs params, metrics, Git SHA, DVC data hash, baseline score, model signature.
3. Best candidate registered with alias `@challenger`; sklearn/LightGBM models exported to ONNX where supported.
4. `make promote MODEL=kt` runs gates on the frozen test set: beats baseline by ≥ 2 points, beats `@champion`, p95 < 100 ms, Pandera pass.
5. Pass → old champion becomes `@previous`, challenger becomes `@champion`; inference-service hot-reloads within 60 s (or `POST /admin/reload`).
6. `make rollback MODEL=kt` moves `@champion` back to `@previous`; every logged prediction keeps its `model_version`.

**Feast (optional path, stretch goal).** One entity `student_concept`, one feature view (attempt count, rolling accuracy over 5 and 20 attempts, time since last attempt); offline store Parquet, online store SQLite. Built in the last MVP week only if on schedule.

**Core data model:** `User`, `Classroom`, `Membership`, `MIProfile(scores[9])`, `Course`, `Chunk(text, embedding, concepts, dikw_level)`, `AdaptedOutput(intelligence, dikw_level, content, cache_key)`, `Job`, `Quiz`, `Exam`, `Attempt`, `Mastery(concept, p)`, `ReviewItem(due_at)`. Migrations with Alembic in each service.

## 8. Testing, CI/CD, monitoring and drift

A PR merges only when lint, tests and data checks pass in under 5 minutes; drift is caught by a daily Airflow DAG and shown in Grafana.

**Testing pyramid**

| Level | What | Tool | Gate |
| --- | --- | --- | --- |
| Unit | Routing, mastery rules, JWT utils, features | pytest | Coverage ≥ 70% on `prizma-common` + business logic |
| Data | Training sets, inference inputs, prediction log | Pandera | Any schema failure blocks the pipeline |
| API | Every endpoint incl. auth failures (section 5) | pytest + FastAPI TestClient | All green |
| Model | Beats baseline, no regression vs champion | pytest on MLflow metrics | Promotion gates (section 7) |
| LLM output | 10 golden PDFs: NLI pass rate, quiz JSON valid, golden score | pytest `-m slow`, nightly and on prompt changes | Pass rate ≥ 95%, score never drops |
| Smoke | kind up, login → upload → lesson → quiz | GitHub Actions + kind | Must pass on `main` |

**GitHub Actions workflows**

- `ci.yml` (every PR): `astral-sh/setup-uv` with cache → `uv sync --frozen` → ruff → pytest per changed service (path filters) → Pandera on the DVC sample → Docker build with layer cache.
- `cd.yml` (merge to `main`): build images → push to GHCR tagged with the Git SHA → kind cluster → `kubectl apply -k` → smoke test.
- `nightly.yml`: golden LLM tests, Trivy image scan, dependency audit.
- Training never runs in CI (cost); CI only checks `dvc.yaml` and metrics files are consistent.

**Docker images**

- Multi-stage: `COPY --from=ghcr.io/astral-sh/uv` → `uv sync --frozen --no-dev` in the builder → copy `.venv` into `python:3.11-slim`.
- One Uvicorn worker per container with `uvloop` + `httptools`; content-service and content-worker share one image.

**Service monitoring (Prometheus + Grafana, `monitoring` profile)**

- `/metrics` on every service through `prizma-common` middleware (rate, errors, latency).
- Custom metrics: `prizma_llm_tokens_total{node}`, `prizma_time_to_first_content_seconds`, `prizma_cache_hit_ratio`, `prizma_model_latency_seconds{model,version}`, `prizma_drift_score{model,feature}`, `prizma_delayed_metric{model,metric}`.
- 3 dashboards (Services, ML quality, Cost) and 4 alerts: error rate > 5% for 5 min, p95 > 500 ms, PSI > 0.2, delayed AUC drop > 5 points.

**ML quality, drift simulation and delayed evaluation (`ml` profile)**

- Reference = training snapshot (DVC); current = last 7 days of the SQLite log.
- Daily Airflow DAG `monitor_models`: Evidently data + prediction drift report, plus PSI per feature, KS test, χ² on predicted classes, mean embedding shift for the DIKW tagger.
- Delayed labels (exam answers for KT, teacher corrections for DIKW, recall at review time) are joined onto `predictions.label` by `id`, then rolling AUC / F1 per `model_version` is computed.
- `make simulate-drift` replays shifted data: new-subject PDFs for DIKW, weaker synthetic students for KT. Expected: drift alert fires, delayed metric drops, a retrain is proposed (never auto-promoted).

## 9. Optimization rules

The biggest savings come from generating less, computing once, and running heavy tools only on demand; quality is protected by a stronger model where it matters and a golden set that every change must pass.

**Quality**

| Lever | Rule |
| --- | --- |
| Right model per task | Strong LLM for format generation only; cheap LLM for extraction and quiz building |
| Few-shot exemplars | 2 reference outputs per intelligence in each generation prompt (9 configs, 1 generator) |
| Structured output | JSON schema for every LLM response: no parsing failures, no retries for format |
| Faithfulness | NLI on factual sentences; failed section regenerated (max 2), then flagged; source chunk shown beside each section |
| Golden set | 10 PDFs scored on every prompt or model change; a drop blocks the merge |
| Model gates | No model goes live without beating its baseline and the champion |

**Speed**

| Lever | Rule | Effect |
| --- | --- | --- |
| Progressive delivery | Data + Information generated first; deeper levels when opened | First content < 60 s |
| Parallel fan-out | 3 formats generated concurrently (LangGraph `Send`) | Wall time ≈ slowest format, not the sum |
| Prompt caching | Shared PDF context sent as a cached prefix | Faster and cheaper repeat calls |
| Batching | Concept extraction per group of chunks; embeddings and NLI in batches of 32 | Fewer calls, full CPU use |
| Local JWT checks | No auth round-trip | ~0.1 ms per request |
| Postgres job queue | `SKIP LOCKED` polling, no scheduler | Jobs start in < 1 s |

**Consumption**

| Lever | Rule | Effect |
| --- | --- | --- |
| Levels on demand | Knowledge + Wisdom only when reached | ~40–60% fewer LLM tokens |
| Generate per group | Top 3 intelligences; Classroom per group (k ≤ 3), never per student | A 30-student class costs ≤ 9 formats instead of 270 |
| Cache + dedup | Key = hash(chunk, intelligence, level, prompt version); near-duplicate chunks reuse output | Re-uploads cost 0 tokens |
| Compute once | Embeddings computed once per chunk and reused by 3 consumers | No repeated inference |
| Int8 ONNX, no PyTorch | Quantized models via onnxruntime | Inference image ~400 MB, RAM ≤ 448 MB |
| Compose profiles | `ml` and `monitoring` only when needed | Day-to-day RAM ≈ 1.4 GB |
| One image, two modes | content API + worker share an image | Half the build time and storage |
| uv | One lock file, cached installs | CI installs in seconds |

**Not built (anti-over-engineering list):** separate API-gateway service, message broker (Kafka, RabbitMQ, Redis), Celery, vector database, service mesh, Kubernetes autoscaling, Helm chart authoring, GraphQL, event sourcing, per-student generation, a fine-tuned LLM.

## 10. MVP planning (9 weeks, all technical requirements)

The MVP cuts features, never infrastructure: Solo mode end to end plus Classroom-lite, with JWT, 3 microservices, the full MLOps chain, drift simulation and the Terraform/kind deploy, in about 225 hours.

**MVP scope**

- **In:** F01–F14, Leitner reviews (F15 baseline), Classroom-lite (create class, join by code/QR, lesson from the class-average profile, shared quiz), α for the MI test.
- **Trained models:** DIKW tagger + knowledge tracing, both with baseline, promotion, rollback and drift monitoring. Pretrained: embeddings + NLI (ONNX int8).
- **Frontend (7 screens):** login/sign-up, MI test, upload + job status, lesson viewer (tabs by format and DIKW level), quiz, progress, teacher class page.
- **Out (full version):** open-answer grading, half-life regression, GMM groups, teacher dashboard, exams with deadline, remediation agent, CFA, SSE progress.

**Week-by-week plan** (one developer, ~25 h/week)

| Week | Goal | Deliverables | Exit gate |
| --- | --- | --- | --- |
| 1 | Foundations + auth | uv workspace, `prizma-common`, Compose `app` profile (Caddy, Postgres), core-service auth (JWT RS256, refresh rotation, roles, JWKS, API keys), Alembic, `ci.yml` | Auth test suite green in GitHub Actions |
| 2 | Lesson pipeline I | content-service + worker (Postgres job queue), PDF parse + chunk, batched concept extraction, top-3 routing | 30-page PDF → chunks + concepts in < 20 s |
| 3 | Lesson pipeline II | 1 generator with 9 configs + few-shot, JSON-schema output, levels on demand, cache + dedup, prompt caching, 10-PDF golden set | First formats < 60 s; rerun is a cache hit |
| 4 | Inference + first model | inference-service, ONNX int8 embeddings + NLI, API key, SQLite log, DVC pipeline, 300 DIKW labels, baseline + LogReg, MLflow tracking + registry, `promote` | DIKW model beats baseline, set as `@champion` |
| 5 | Learning loop | MI test + profile, quiz agent, QCM grading, next-step rules, Leitner reviews, knowledge tracing (ASSISTments, LightGBM vs baseline) | KT beats baseline; mastery updates after each quiz |
| 6 | Frontend + Classroom-lite | 7 screens, create/join class with QR, class-average lesson | Full Solo flow and class join work in the browser |
| 7 | Monitoring + model ops | `monitoring` profile (Prometheus, 3 Grafana dashboards), Airflow `monitor_models` DAG (Evidently + PSI/KS/χ²), delayed-label join, `simulate-drift`, `rollback`, `cd.yml` | Drift demo fires an alert; rollback takes one command |
| 8 | Infrastructure | Terraform (kind cluster, namespaces, secrets), Kustomize manifests, kind smoke test in CI, security test suite | `terraform apply` + smoke test green |
| 9 | Hardening + buffer | Check against the RAM/latency/token budgets, nightly golden tests, Feast (stretch), README + demo video | All MVP acceptance criteria met (section 12) |

**Buffer rule.** If a week slips, cut Feast, then UI polish, then Classroom-lite. Never cut tests, the prediction log, promotion/rollback or drift monitoring: those are the graded requirements.

## 11. Full roadmap (15 weeks)

The full version is the 9-week MVP followed by three 2-week increments; each starts only after the previous gate passes (one developer, ~25 h/week).

| Weeks | Phase | Content | Gate |
| --- | --- | --- | --- |
| 1–9 | **MVP** | 3 services + JWT, lesson pipeline with levels on demand, DIKW + KT models, ONNX inference, MLflow, DVC, SQLite log, drift simulation, promote/rollback, Terraform + kind, CI/CD | Every MVP acceptance criterion checked (section 12) |
| 10–11 | Classroom complete | GMM class groups (k ≤ 3), per-group generation, teacher dashboard, exams with deadline feeding knowledge tracing | A 30-student class costs ≤ 9 generated formats; dashboard shows mastery per concept |
| 12–13 | Assessment depth | Open-answer grader, remediation agent, half-life regression replaces Leitner, SSE job progress | Grader and half-life model beat their baselines and pass promotion gates |
| 14–15 | Validation and release | MI pilot (n ≥ 200), EFA → CFA, load test (50 users), OWASP API Top 10 review, golden set grown to 25 PDFs, docs, demo | Release: v1.0 tagged, full acceptance passed |

**Status (2027-01-02):** weeks 1–15 are built, except what needs people or data from outside: the MI pilot (n ≥ 200, the tool is ready) and the training of the half-life model (Leitner runs until then). Results and differences from this document are in [DECISIONS.md](DECISIONS.md).

No increment adds infrastructure: a new model enters through DVC + MLflow + promotion gates, a new feature through a PR with tests.

## 12. Risks and acceptance criteria

The main risk is scope versus time, handled by the 9-week plan and the buffer rule; every acceptance criterion is a measurable check.

**Risks**

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Scope vs time (one developer) | MVP slips | 9-week plan, buffer rule (section 10), features only after acceptance passes |
| DIKW labels are subjective | Tagger quality capped | Labelling guide, 50 chunks double-labelled, Cohen’s κ reported |
| No real MI data for CFA | Weak psychometric validation | Pilot with classmates (target n ≥ 200); α in MVP, CFA in full version |
| LLM hallucination | Wrong lesson content | NLI check, golden set, source chunk shown beside each section |
| LLM cost or rate limits | Slow or failed jobs | Levels on demand, cache, cheap model for most nodes, daily lesson quota per user |
| SQLite with several writers | Locked writes | One inference-service replica, WAL mode |
| kind on a laptop | RAM pressure | kind only in CI and for the demo; Compose for development |
| Brief names Poetry + venv | Grading question | Report explains uv replaces both; `pyproject.toml` stays standard |

**Acceptance criteria (MVP)**

- [ ] A student signs up, takes the MI test, uploads a 30-page PDF and reads the first 3 adapted formats in < 60 s.
- [ ] Opening a deeper level generates or serves it in < 20 s; a re-upload costs 0 LLM tokens.
- [ ] A teacher creates a class; a student joins by code; both see the class lesson.
- [ ] Expired, wrong-role, other-user and reused-refresh-token requests are rejected (tests green).
- [ ] `/predict/*` rejects calls without a valid API key; every SQLite prediction row has a `model_version`.
- [ ] DIKW and KT models beat their baselines on the frozen test set; runs visible in MLflow.
- [ ] `make promote` and `make rollback` change `@champion`, and the API serves the new version within 60 s.
- [ ] `make simulate-drift` triggers the drift alert and the delayed-metric drop in Grafana.
- [ ] CI runs lint, tests and Pandera on every PR in < 5 min; CD deploys to kind and passes the smoke test.
- [ ] `app` profile stays ≤ 1.5 GB RAM; ≤ 35k tokens per 30-page lesson; ≥ 95% NLI pass rate on the golden set.
