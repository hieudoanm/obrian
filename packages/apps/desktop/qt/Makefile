# OBrian Desktop — desktop app development tasks.
#
#   make dev      watch src/ and restart the app on changes
#   make run      launch the app once
#   make sync     install/sync dependencies (uv)
#   make test     run the test suite (offscreen Qt)
#   make lint     ruff check + format check
#   make build    build wheel + sdist

UV ?= uv
PY ?= uv run python

.PHONY: dev run sync test lint format build clean

dev:
	$(PY) scripts/dev.py

run:
	$(PY) -m obrian_desktop

sync:
	$(UV) sync --group dev

test:
	QT_QPA_PLATFORM=offscreen $(UV) run pytest -q -m "not integration"

test-integration:
	QT_QPA_PLATFORM=offscreen $(UV) run pytest -q -m integration

test-scientific:
	QT_QPA_PLATFORM=offscreen $(UV) run pytest -q tests/test_scientific.py tests/test_validation.py

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

build:
	$(UV) build

clean:
	rm -rf dist .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
