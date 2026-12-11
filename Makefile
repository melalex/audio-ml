#!make

include .env
export

.DEFAULT_GOAL := help

# venv/dvc work that must not run concurrently (it races on .venv).
.NOTPARALLEL:

UV     ?= uv
PYTHON := .venv/bin/python

# dvc.yaml stages shell out to bare `python3 -m audio_ml.…`, so the venv's bin/
# has to be first on PATH when we drive dvc.
DVC := PATH="$(CURDIR)/.venv/bin:$$PATH" $(PYTHON) -m dvc

.PHONY: help install deps clean \
	lint format format-check typecheck test check \
	dvc-repro dvc-status dvc-dag dvc-metrics dvc-exp-run dvc-exp-show dvc-exp-diff dvc-exp-branch

help:
	@echo "Targets:"
	@echo "  install        Create .venv and install all deps (incl. dev group + extras)"
	@echo "  deps           Re-sync deps only (no extras)"
	@echo "  lint           ruff check"
	@echo "  format         ruff format + ruff check --fix (rewrites files)"
	@echo "  format-check   ruff format --check"
	@echo "  typecheck      pyright"
	@echo "  test           pytest"
	@echo "  check          lint + format-check + typecheck + test"
	@echo "  dvc-repro      dvc repro              (ARGS=... passes extra flags)"
	@echo "  dvc-status     dvc status"
	@echo "  dvc-dag        dvc dag"
	@echo "  dvc-metrics    dvc metrics show"
	@echo "  dvc-exp-run    dvc exp run            (e.g. ARGS=\"-S train.learning_rate=3e-4\")"
	@echo "  dvc-exp-show   dvc exp show"
	@echo "  dvc-exp-diff   dvc exp diff           (ARGS=\"<exp-a> <exp-b>\")"
	@echo "  dvc-exp-branch dvc exp branch         (ARGS=\"<exp-name> <branch-name>\")"
	@echo "  clean          Remove caches and build artifacts (never data/)"

install:
	$(UV) sync --all-extras

deps:
	$(UV) sync

# --- Static analysis / tests (config in pyproject.toml) ----------------------
lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

format-check:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run pyright

test:
	$(UV) run pytest $(ARGS)

check: lint format-check typecheck test

# --- DVC pipeline (dvc.yaml / params.yaml) -----------------------------------
dvc-repro: deps
	$(DVC) repro $(ARGS)

dvc-status: deps
	$(DVC) status $(ARGS)

dvc-dag: deps
	$(DVC) dag $(ARGS)

dvc-metrics: deps
	$(DVC) metrics show $(ARGS)

dvc-exp-run: deps
	$(DVC) exp run $(ARGS)

dvc-exp-show: deps
	$(DVC) exp show $(ARGS)

dvc-exp-diff: deps
	$(DVC) exp diff $(ARGS)

dvc-exp-branch: deps
	$(DVC) exp branch $(ARGS)

# Never removes data/ - data/external holds the raw downloads; delete by hand.
clean:
	rm -rf ./*.log .pytest_cache .ruff_cache build dist
	find . -path ./.venv -prune -o \( -name __pycache__ -o -name '*.egg-info' \) -print -exec rm -rf {} +
