# Prizma

Turn one course PDF into lessons shaped for Gardner's 9 intelligences, and climb them from Data to
Wisdom (DIKW). A short test finds how you learn best, the lesson comes in your top three formats,
and a level opens once its quizzes show that you master the one before. Scanned PDFs work too, and
sections are written as you read, so the first lesson is there in seconds.

- **Spec:** [docs/CAHIER_DES_CHARGES.md](docs/CAHIER_DES_CHARGES.md)
- **Where the build differs from it, and what was measured:** [docs/DECISIONS.md](docs/DECISIONS.md)

```mermaid
flowchart LR
  B[Browser] --> C[Caddy<br/>HTTPS, React build, rate limit]
  C --> K[core<br/>accounts, MI test, classes, mastery]
  C --> T[content API<br/>uploads, lessons, quizzes]
  C --> I[inference<br/>embeddings, NLI, DIKW, mastery, grades, reviews]
  W[content worker<br/>LangGraph, LLM] --> I
  T & W & K --> P[(PostgreSQL<br/>one schema each)]
  K --> I
  A[Airflow] --> I
  A --> M[MLflow registry]
  I -. loads @champion .-> M
  G[Grafana] --> R[Prometheus] --> K & T & W & I
```

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/), and a free [Groq](https://console.groq.com) key.
`make` is used below; on Windows use Git Bash, or copy the command lines from the
[Makefile](Makefile) (`make help` lists them all).

```bash
uv sync
make env keys          # then set POSTGRES_PASSWORD and LLM_PRIMARY_KEY in .env
make up                # https://localhost:8443
make service-keys up   # the services' own API keys, once; renew them every 90 days
make smoke             # MI test, upload, lesson, quiz, next level, class, erasure
make gate-classroom    # a class of 30: groups, an exam, the dashboard (uses the LLM)
make load-test         # 50 learners at once (use the mock LLM: infra/k8s/ci/mock_llm.py)
```

The browser warns about the certificate: it comes from Caddy's own local authority. Create teachers
on the sign-up page, and an admin with `make admin EMAIL=you@example.com`.

When Groq's free quota is used up, a local model takes over: install [Ollama](https://ollama.com)
and run `ollama pull llama3.2:3b` (2 GB). It writes short lessons and a simple quiz in about two
minutes a section on a CPU, and Groq replaces them later. Without Groq and Ollama the app still
runs: concepts come from text analysis and lessons wait.

Any PDF up to 50 MB and 600 pages works: typed or scanned, slides, columns, in any language (scans:
printed English only). A locked or damaged file is refused with the reason.

## Models

Four models are trained here and two are pretrained (MiniLM embeddings and NLI, ONNX int8).

| Model | Data | Test result | Best baseline |
| --- | --- | --- | --- |
| DIKW tagger | 300 passages from 17 open PDFs, split by PDF, **labelled by an LLM, not checked by hand** | Macro-F1 0.546 (95% CI 0.43–0.63, 44 passages) | 0.387 |
| Knowledge tracing | ASSISTments 2009–2010, split by student | AUC 0.758 | 0.620 |
| Open answers | ASAP-SAS, 6,000 answers to 10 questions, split by question | Weighted kappa 0.428 (two people: 0.841), practice only | 0.120 |

```bash
make models corpus                     # pretrained models, training PDFs, passages to label
make suggest accept                    # LLM labels; `make label` to check them by hand
make kt-data grade-data train          # DVC pipeline: validate, split, train, compare
make ml-up                             # MLflow :5000, Airflow :8090
make register promote MODEL=kt         # gates on the frozen test set, live within 60 s
make rollback MODEL=kt
```

`make validate-mi` checks the MI test itself by factor analysis, once 200 people have taken it.

Promotion refuses a model that does not beat both its baseline and the current champion.

## Monitoring

```bash
make monitoring-up ml-up   # Grafana :3000 (Services, ML quality, Cost), Prometheus :9090
make simulate-drift        # both ML alerts fire and a retrain is proposed
make simulate-normal       # usual traffic: nothing fires
make monitor               # back to the real figures
```

Airflow joins late quiz results to predictions every day, measures drift (PSI, KS, chi-squared,
Evidently report) and proposes a retrain. It never promotes a model.

## Kubernetes

With `terraform`, `kind` and `kubectl`: `make k8s-up k8s-smoke k8s-down`. Terraform creates the
cluster, the namespace and every secret; Kustomize deploys the app with a mock LLM. The state file
holds the generated secrets, stays on your machine and is ignored by Git.

## Develop

```bash
make test lint    # pytest on a throw-away Postgres, ruff
make web-dev      # frontend with hot reload on http://localhost:5173
make web-test
```

| Path | What |
| --- | --- |
| `services/core`, `services/content`, `services/inference` | the three FastAPI services |
| `libs/prizma-common` | JWT checks, settings, logs, metrics, shared features |
| `frontend` | React + Vite |
| `ml`, `dags` | training, registry, drift, Airflow |
| `infra` | Compose, Caddy, MLflow, Airflow, monitoring, Terraform, Kubernetes |

CI tests what changed on every pull request. After a merge to `main`, CD pushes the images to GHCR
and runs the smoke test on a kind cluster. Every night: golden LLM tests (needs the
`LLM_PRIMARY_KEY` repository secret), image scan and dependency audit.

## Data

Knowledge tracing uses the
[ASSISTments 2009–2010 skill builder data](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010)
(the corrected file). The answer grader uses the
[ASAP-SAS answers](https://doi.org/10.5281/zenodo.7641696) (CC BY 4.0). Sources and licences of the training PDFs are in
[ml/corpus.json](ml/corpus.json). Neither is in this repository.
