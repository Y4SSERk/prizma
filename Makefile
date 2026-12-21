# Prizma developer commands. On Windows run them from Git Bash (make via `winget install GnuWin32.Make`
# or `choco install make`), or copy the command lines.
COMPOSE := docker compose -f infra/compose/docker-compose.yml --env-file .env --profile app
TEST_DB := prizma-test-db

.PHONY: install env keys up down logs ps admin test test-db test-db-stop lint format

install:            ## Install the whole uv workspace (dev deps included)
	uv sync

env:                ## Create .env from the example if missing
	@test -f .env || (cp .env.example .env && echo "created .env: set POSTGRES_PASSWORD")

keys:               ## Generate the RS256 key pair into ./secrets
	uv run python scripts/gen_keys.py

up: env             ## Build and start the app profile
	@test -f secrets/jwt_private.pem || $(MAKE) keys
	$(COMPOSE) up -d --build --wait

down:               ## Stop the app profile
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

admin:              ## Create an admin: make admin EMAIL=you@example.com
	$(COMPOSE) exec -T -e ADMIN_PASSWORD core python -m core_service.cli create-admin --email $(EMAIL)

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
