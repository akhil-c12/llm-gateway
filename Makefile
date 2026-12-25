SHELL := /bin/bash
IMAGE ?= llm-gateway:dev
CLUSTER ?= llm-gateway
TEST_REDIS_URL ?= redis://localhost:6379/15
TEST_DATABASE_URL ?= postgresql+asyncpg://gateway:gateway@localhost:5432/gateway_test

.DEFAULT_GOAL := help
.PHONY: help install lint fmt typecheck test test-integration run migrate key \
        compose-up compose-down docker-build helm-lint kind-up deploy-local kind-down loadtest sweep

help: ## List targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Install dependencies and pre-commit hooks
	uv sync
	uv run pre-commit install

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format and fix
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## mypy (strict)
	uv run mypy

test: ## Unit tests (no services needed; integration tests are skipped)
	uv run pytest tests/unit

test-integration: ## All tests against Redis + Postgres (e.g. from `make compose-up`)
	TEST_REDIS_URL=$(TEST_REDIS_URL) TEST_DATABASE_URL=$(TEST_DATABASE_URL) \
	  uv run pytest --cov --cov-report=term-missing

run: ## Run the gateway locally on :8080
	uv run llm-gateway serve --port 8080

migrate: ## Apply database migrations
	uv run alembic upgrade head

key: ## Create an API key: make key NAME=me
	uv run llm-gateway create-key $(or $(NAME),dev)

compose-up: ## Start gateway + Postgres + Redis in Docker
	docker compose up --build -d --wait

compose-down: ## Stop the Docker stack
	docker compose down -v

docker-build: ## Build the container image
	docker build -t $(IMAGE) .

helm-lint: ## Lint the chart and validate rendered manifests
	helm lint deploy/helm/llm-gateway
	helm template gw deploy/helm/llm-gateway | kubeconform -strict -summary -kubernetes-version 1.31.0

kind-up: ## Create a local kind cluster
	kind create cluster --name $(CLUSTER) --wait 60s

deploy-local: docker-build ## Build, load into kind and install with Postgres/Redis
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	kubectl apply -f deploy/kind/dependencies.yaml
	kubectl wait --for=condition=available deploy/postgres deploy/redis --timeout=120s
	helm upgrade --install gw deploy/helm/llm-gateway -f deploy/kind/values.yaml --wait --timeout 3m

kind-down: ## Delete the kind cluster
	kind delete cluster --name $(CLUSTER)

loadtest: ## Run async load test against running gateway (pass BASE_URL, API_KEY, MODEL)
	uv run python scripts/loadtest.py

sweep: ## Measure semantic cache hit rate vs hard-negative false positives
	uv run python scripts/semantic_sweep.py
