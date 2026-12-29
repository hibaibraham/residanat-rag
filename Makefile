.PHONY: install test lint reproduce api

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev,retrieval,generation,app]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests app
	$(PYTHON) -m ruff format --check src tests app

reproduce:
	PYTHON=$(PYTHON) bash scripts/reproduce_all.sh

api:
	$(PYTHON) -m uvicorn app.backend.main:app --port 8000
