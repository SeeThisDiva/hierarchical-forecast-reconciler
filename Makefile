.PHONY: setup test profile reproduce lint typecheck stress app clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy

setup:
	chmod +x setup.sh && ./setup.sh

test:
	$(PYTEST) -v --cov=reconciler --cov-report=term-missing tests/

profile:
	$(PYTHON) -m reconciler.cli profile

reproduce:
	$(PYTHON) -m reconciler.cli reproduce

lint:
	$(RUFF) check src tests app scripts

typecheck:
	$(MYPY) src

stress:
	$(PYTHON) scripts/stress_test.py

app:
	$(STREAMLIT) run app/simulator.py

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache src/**/__pycache__ tests/__pycache__
