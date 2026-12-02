SHELL := /bin/bash
UV ?= uv
PY ?= .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help venv install dev ingest ask answer demo drill test lint check-model clean

help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

install: venv ## Create .venv and install deps
	$(UV) pip install --python $(PY) -r requirements.txt

venv: ## Create .venv from the managed Python 3.12
	[ -x $(PY) ] || $(UV) venv --python 3.12 .venv

dev: ## Run the API with reload on :8000
	$(PY) -m uvicorn src.api.main:app --reload --port 8000

ingest: ## Build corpus artifacts (Phase 1–3: load, chunk, embed)
	$(PY) -m src.ingest

ask: ## Retrieval probe: make ask Q="exit load of HDFC Mid Cap?"
	@test -n "$(Q)" || { echo 'usage: make ask Q="<question>"'; exit 1; }
	$(PY) -m src.stages.retriever --query "$(Q)"

answer: ## Answer probe: make answer Q="exit load of HDFC Mid Cap?"
	@test -n "$(Q)" || { echo 'usage: make answer Q="<question>"'; exit 1; }
	$(PY) -m src.stages.generator --query "$(Q)"

demo: ## Run the 12-question live demo (API must be running)
	$(PY) scripts/demo.py

drill: ## Run a drill: make drill D=pii|resilience
	@test -n "$(D)" || { echo 'usage: make drill D=pii|resilience'; exit 1; }
	$(PY) scripts/$(D)_drill.py

test: ## Run the test suite
	$(PY) -m pytest

lint: ## Ruff
	$(PY) -m ruff check .

check-model: ## Phase 0 gate: verify GROQ_MODEL against the live Groq API
	$(PY) scripts/check_groq_model.py

clean: ## Remove caches (keeps .venv and data)
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
