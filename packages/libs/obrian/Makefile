# OBrian Python package — SDK/CLI development tasks.
#
#   make sync     install/sync dependencies (uv)
#   make test     run tests with coverage gate
#   make lint     ruff check + format check
#   make format   ruff check --fix + format
#   make build    build wheel + sdist
#   make desktop   launch OBrian Desktop from the desktop package (dev)

UV ?= uv

.PHONY: sync test lint format build studio clean

sync:
	$(UV) sync --frozen --extra dev --extra serve --extra sdk --extra hf --extra benchmark

test:
	$(UV) run pytest --cov=obrian --cov-report=term-missing --cov-fail-under=90

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

build:
	$(UV) build

desktop:
	cd ../../apps/desktop/qt && $(MAKE) dev

clean:
	rm -rf dist .pytest_cache .ruff_cache htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
