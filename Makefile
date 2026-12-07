.PHONY: install lint format test test-cov train clean

install:
	uv sync --extra dev

lint:
	uv run ruff check credit_scorecard skorecard tests
	uv run ruff format --check credit_scorecard

format:
	uv run ruff check --fix credit_scorecard
	uv run ruff format credit_scorecard

test:
	uv run pytest

test-cov:
	uv run pytest --cov=credit_scorecard --cov=skorecard --cov-report=term-missing

train:
	uv run python -m credit_scorecard.cli train --config configs/scorecard_config.yaml

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage artifacts build dist *.egg-info
