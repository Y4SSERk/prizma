# Prizma developer commands. On Windows run them from Git Bash (make via `winget install GnuWin32.Make`
# or `choco install make`), or copy the command lines.
FILES := docker compose -f infra/compose/docker-compose.yml --env-file .env
COMPOSE := $(FILES) --profile app
ML := $(COMPOSE) --profile ml
MONITORING := $(COMPOSE) --profile monitoring
IN_AIRFLOW := MSYS_NO_PATHCONV=1 $(ML) exec -T airflow /opt/prizma/.venv/bin/python -m
TEST_DB := prizma-test-db
MODEL ?= dikw

.PHONY: help install env keys up down logs ps admin service-keys models ca smoke gate-classroom load-test web-dev web-test \
	ml-up ml-down corpus suggest accept label kappa kt-data train register retrain promote rollback \
	grade-data review-data alpha validate-mi monitor simulate-drift simulate-normal monitoring-up monitoring-down \
	k8s-up k8s-smoke k8s-down test test-db test-db-stop lint format

help:               ## List the commands
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 20

# --- app ------------------------------------------------------------------------------------------

install:            ## Install the whole uv workspace (dev deps included)
	uv sync

env:                ## Create .env from the example if missing
	@test -f .env || (cp .env.example .env && echo "created .env: set POSTGRES_PASSWORD")

keys:               ## Generate the RS256 key pair into ./secrets
	uv run python scripts/gen_keys.py

up: env             ## Build and start the app on https://localhost:8443
	@test -f secrets/jwt_private.pem || $(MAKE) keys
	$(COMPOSE) up -d --build --wait

down:               ## Stop everything
	$(FILES) --profile "*" down

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

admin:              ## Create an admin: make admin EMAIL=you@example.com
	$(COMPOSE) run --rm --no-deps -T -e ADMIN_PASSWORD core python -m core_service.cli create-admin --email $(EMAIL)

service-keys:       ## Create the services' API keys into .env (stack must be up), then `make up`
	uv run python scripts/service_keys.py

ca:                 ## Save Caddy's local CA, so scripts and the dev server can verify HTTPS
	@MSYS_NO_PATHCONV=1 $(COMPOSE) exec -T caddy cat /data/caddy/pki/authorities/local/root.crt > secrets/caddy_root.crt

smoke: ca           ## End-to-end check of the running stack: make smoke PDF=course.pdf
	uv run python scripts/smoke.py $(if $(PDF),--pdf $(PDF))

gate-classroom:     ## Weeks 10-11 gate: a class of 30, its groups, an exam, the dashboard (stack must be up)
	MSYS_NO_PATHCONV=1 $(COMPOSE) run --rm --no-deps -T -v "$(CURDIR)/scripts:/gate:ro" content python /gate/classroom_gate.py

load-test: ca       ## Weeks 14-15 gate: fifty learners at once (stack must be up, with the mock LLM)
	MSYS_NO_PATHCONV=1 $(COMPOSE) run --rm --no-deps -T -v "$(CURDIR)/scripts:/gate:ro" \
	  -v "$(CURDIR)/secrets/caddy_root.crt:/ca.crt:ro" content python /gate/load_test.py

web-dev: ca         ## Frontend with hot reload on http://localhost:5173 (stack must be up)
	npm --prefix frontend install
	npm --prefix frontend run dev

web-test:           ## Type check, test and build the frontend
	npm --prefix frontend ci
	npm --prefix frontend test
	npm --prefix frontend run build

# --- models ---------------------------------------------------------------------------------------

models:             ## Download the pretrained ONNX models (tests and training)
	uv run python scripts/fetch_models.py

ml-up:              ## MLflow on http://127.0.0.1:5000 and Airflow on http://127.0.0.1:8090
	GIT_SHA=$$(git rev-parse HEAD) $(ML) up -d --build --wait mlflow airflow

ml-down:
	$(ML) stop mlflow airflow

corpus:             ## Download the training PDFs and sample the chunks to label
	uv run python -m prizma_ml.corpus fetch
	uv run dvc --cd ml repro prepare

suggest:            ## LLM label suggestions (resumable, uses the free daily quota)
	uv run python -m prizma_ml.suggest

accept:             ## Take the LLM suggestions nobody checked as labels (marked source=llm)
	uv run python -m prizma_ml.label accept

label:              ## Check the labels by hand on http://127.0.0.1:8765
	uv run python -m prizma_ml.label

kappa:              ## Agreement between your blind labels and the LLM
	uv run python -m prizma_ml.label kappa

kt-data:            ## Download ASSISTments 2009 (64 MB) for knowledge tracing
	uv run python -m prizma_ml.kt fetch

grade-data:         ## Download the scored short answers (1.5 MB) for the grader
	uv run python -m prizma_ml.grade fetch

review-data:        ## Thin the Duolingo log (downloaded by hand) and train on it: make review-data FILE=learning_traces.13m.csv.gz
	uv run python -m prizma_ml.review thin "$(FILE)"
	uv run dvc --cd ml repro review_train

train:              ## Run the DVC pipeline (validate, split, train, compare with baselines)
	uv run dvc --cd ml repro train kt_train grade_train

register:           ## Log the trained model to MLflow as @challenger: make register MODEL=kt
	uv run python -m prizma_ml.registry register --model $(MODEL)

retrain:            ## The same through Airflow (train, then @challenger): make retrain MODEL=kt
	$(ML) exec -T airflow python start.py trigger $(MODEL)

promote:            ## Gates on the frozen test set, then @champion: make promote MODEL=dikw
	uv run python -m prizma_ml.registry promote --model $(MODEL)

rollback:           ## Put the previous champion back: make rollback MODEL=dikw
	uv run python -m prizma_ml.registry rollback --model $(MODEL)

alpha:              ## Cronbach's alpha of the MI test, from the anonymous answers
	$(COMPOSE) run --rm --no-deps -T core python -m core_service.cli export-mi | uv run python -m prizma_ml.alpha

validate-mi:        ## Factor analysis of the MI test (200 respondents or more)
	$(COMPOSE) run --rm --no-deps -T core python -m core_service.cli export-mi | uv run python -m prizma_ml.validate_mi

# --- monitoring -----------------------------------------------------------------------------------

monitoring-up:      ## Prometheus on http://127.0.0.1:9090 and Grafana on http://127.0.0.1:3000
	$(MONITORING) up -d prometheus grafana

monitoring-down:
	$(MONITORING) stop prometheus grafana

monitor:            ## Run the daily drift check now (also clears a simulation)
	$(IN_AIRFLOW) prizma_ml.monitor labels
	$(IN_AIRFLOW) prizma_ml.monitor check
	$(IN_AIRFLOW) prizma_ml.monitor propose

simulate-drift:     ## Shifted traffic, then the check: both ML alerts fire (ml-up and monitoring-up first)
	$(IN_AIRFLOW) prizma_ml.simulate --scenario shifted

simulate-normal:    ## The control: usual traffic, no alert
	$(IN_AIRFLOW) prizma_ml.simulate --scenario normal

# --- Kubernetes (needs terraform, kind and kubectl) -------------------------------------------------

k8s-up:             ## kind cluster, secrets and the app with a mock LLM, on https://localhost:9443
	bash scripts/k8s.sh up

k8s-smoke:
	bash scripts/k8s.sh smoke

k8s-down:           ## Delete the cluster
	bash scripts/k8s.sh down

# --- quality --------------------------------------------------------------------------------------

test-db:            ## Disposable Postgres for the test suite on 127.0.0.1:55432
	@docker start $(TEST_DB) >/dev/null 2>&1 || MSYS_NO_PATHCONV=1 docker run -d --name $(TEST_DB) \
		-e POSTGRES_USER=prizma -e POSTGRES_PASSWORD=prizma -e POSTGRES_DB=prizma_test \
		-p 127.0.0.1:55432:5432 --tmpfs /var/lib/postgresql/data postgres:16-alpine >/dev/null
	@until docker exec $(TEST_DB) pg_isready -U prizma >/dev/null 2>&1; do sleep 1; done

test-db-stop:
	docker rm -f $(TEST_DB)

test: test-db       ## Run the test suite
	uv run pytest

lint:               ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format:             ## Auto-fix lint and format
	uv run ruff check . --fix
	uv run ruff format .
