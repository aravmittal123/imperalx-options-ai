# ImperalX — common developer tasks.
# Every target below runs with no credentials and no network.

.PHONY: help install install-all setup doctor test test-fast test-dashboard lint format \
        typecheck check smoke demo backtest scan session dashboard verify clean

PY ?= python
VENV ?= .venv
BIN := $(VENV)/bin

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install the core package plus dev tooling
	$(PY) -m pip install -e ".[dev]"

install-all:  ## Install everything, including optional integrations
	$(PY) -m pip install -e ".[all]"

setup:  ## First-run setup: create .env, check prerequisites
	$(PY) scripts/setup_env.py

doctor:  ## Report what works on this machine
	imperalx doctor

test:  ## Run the full test suite
	pytest

test-fast:  ## Run everything except the integration and dashboard tests
	pytest tests/unit tests/risk tests/execution tests/backtesting -q

test-dashboard:  ## Render every dashboard view (needs the dashboard extra)
	pytest tests/dashboard -v

lint:  ## Lint
	ruff check src tests scripts dashboard
	ruff format --check src tests scripts dashboard

format:  ## Autoformat and autofix
	ruff format src tests scripts dashboard
	ruff check src tests scripts dashboard --fix

typecheck:  ## Static type check
	mypy

check: lint typecheck test  ## Everything CI runs

smoke:  ## End-to-end smoke test on synthetic data
	$(PY) scripts/smoke_test.py

demo:  ## The scripted demo: approve, NO_TRADE, veto, and the gate holding
	$(PY) scripts/demo.py

backtest:  ## Run a backtest and write the report set
	imperalx backtest --env backtest --every 3

scan:  ## Scan the configured universe
	imperalx research scan --env backtest

session:  ## Run the paper loop (dry run — add --execute yourself to submit)
	imperalx paper session --env backtest --cycles 5

dashboard:  ## Launch the Streamlit dashboard
	imperalx dashboard --env backtest

verify:  ## Verify Alpaca paper connectivity (read-only, places no orders)
	$(PY) scripts/verify_alpaca.py --env paper

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf data/cache artifacts/backtest
