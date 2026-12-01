PYTHON ?= python3.11
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: install data explore split questions questions-dry review review-sample validated test lint format eval report bootstrap dev-split pairs-dry pairs pairs-review pairs-review-stats api

install:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) -m src.ingest.download
	$(PY) -m src.ingest.build_corpus
	$(PY) -m src.ingest.chunk

explore:
	$(PY) -m src.ingest.explore

split:
	$(PY) -m src.evaluation.split

questions-dry:
	$(PY) -m src.evaluation.generate_questions

questions:
	$(PY) -m src.evaluation.generate_questions --call

review:
	$(PY) -m src.evaluation.review

review-sample:
	$(PY) -m src.evaluation.review --sample 80 --seed 42

validated:
	$(PY) -m src.evaluation.build_validated

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

format:
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/ruff format .

eval:
	$(PY) -m src.retrieval.run $(EXP)

report: bootstrap
	$(PY) -m src.evaluation.report

bootstrap:
	$(PY) -m src.evaluation.bootstrap

dev-split:
	$(PY) -m src.training.dev_split

pairs-dry:
	$(PY) -m src.training.generate_pairs

pairs:
	$(PY) -u -m src.training.generate_pairs --call

pairs-review:
	$(PY) -m src.training.review_pairs --sample

pairs-review-stats:
	$(PY) -m src.training.review_pairs --stats

api:
	@echo "Not implemented yet"; exit 1
