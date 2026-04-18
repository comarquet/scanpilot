.PHONY: help install test pytest lint format typecheck check docker-up docker-down docker-logs pipeline app

help: ## Show available commands
	@echo "Common commands:"
	@echo "  make install      - Sync dependencies (including dev)"
	@echo "  make test         - Run full pytest suite"
	@echo "  make lint         - Run ruff linter"
	@echo "  make format       - Run ruff formatter"
	@echo "  make typecheck    - Run type checker"
	@echo "  make check        - Run lint + typecheck + tests"
	@echo "  make docker-up    - Start pgvector Postgres (docker compose up -d)"
	@echo "  make docker-down  - Stop pgvector Postgres"
	@echo "  make docker-logs  - Show pgvector container logs"
	@echo "  make pipeline     - Run SEG extraction pipeline + generate HTML report"
	@echo "  make app          - Launch the Gradio UI"

install: ## Install and sync project dependencies
	uv sync --dev

test: pytest ## Default test target

pytest: ## Run pytest suite
	uv run pytest -q

lint: ## Run linter
	uv run ruff check .

format: ## Format code
	uv run ruff format .

typecheck: ## Run type checking
	uv run ty check

check: ## Run lint, typecheck and tests
	$(MAKE) lint
	$(MAKE) typecheck
	$(MAKE) test

docker-up: ## Start pgvector Postgres
	docker compose up -d

docker-down: ## Stop pgvector Postgres
	docker compose down

docker-logs: ## Show pgvector container logs
	docker compose logs -f pgvector

pipeline: ## Extract SEG from bundled registry, upload to Orthanc, generate HTML report
	uv run orthanc-pipeline --output results/ --report results/report.html

app: ## Launch the Gradio radiologist UI
	uv run python app.py
