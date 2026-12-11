NB ?=
NOTEBOOKS := $(shell find . -name '*.ipynb' -not -path './.venv/*' | sort)

.PHONY: help sync format run

help:
	@echo "Targets:"
	@echo "  sync                 uv sync the benchmark environment"
	@echo "  format NB=<file>     normalize notebook JSON in place"
	@echo "  run NB=<file>        execute a notebook headless (default: all)"
	@echo "NB=<file> runs a single notebook, e.g. NB=compare_models_eeg.ipynb make run"

sync:
	uv sync

format:
	uv run jupyter nbconvert --to notebook --inplace $(or $(NB),$(NOTEBOOKS))

run:
	uv run jupyter nbconvert --to notebook --execute --inplace $(or $(NB),$(NOTEBOOKS))
