# Notebooks: all.ipynb + single/*.ipynb (25 total)
NOTEBOOKS := $(shell find . -name '*.ipynb' -not -path './.venv/*' | sort)
NB ?=

.PHONY: help format run

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-8s %s\n", $$1, $$2}'

format: ## Normalize every notebook (nbformat rewrite, keeps outputs)
	uv run jupyter nbconvert --to notebook --inplace $(or $(NB),$(NOTEBOOKS))

run: ## Execute every notebook headlessly, in place (needs pulled checkpoints)
	uv run jupyter nbconvert --to notebook --execute --inplace $(or $(NB),$(NOTEBOOKS))
