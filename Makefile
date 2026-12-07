.PHONY: install lint format test test-cov train clean

install:
	uv sync --python 3.13 --extra dev

lint:
	uv run ruff check src/credit_scorecard tests/test_credit_scorecard_pipeline.py
	uv run ruff format --check src/credit_scorecard tests/test_credit_scorecard_pipeline.py

format:
	uv run ruff check --fix src/credit_scorecard tests/test_credit_scorecard_pipeline.py
	uv run ruff format src/credit_scorecard tests/test_credit_scorecard_pipeline.py

test:
	uv run pytest --ignore=tests/core/test_docstring.py --ignore=tests/core/test_manual_bucketer_app.py

test-cov:
	uv run pytest --ignore=tests/core/test_docstring.py --ignore=tests/core/test_manual_bucketer_app.py --cov=credit_scorecard --cov=skorecard --cov-report=term-missing

train:
	uv run python -m credit_scorecard.cli train --config configs/scorecard_config.yaml

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage artifacts build dist *.egg-info
