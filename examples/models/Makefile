# Top-level notebooks only: all.ipynb + sdk-tour.ipynb
NOTEBOOKS := $(shell find . -maxdepth 1 -name '*.ipynb' | sort)
NB ?=

.PHONY: help format run scripts

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-8s %s\n", $$1, $$2}'

format: ## Normalize every notebook (nbformat rewrite, keeps outputs)
	uv run jupyter nbconvert --to notebook --inplace $(or $(NB),$(NOTEBOOKS))

run: ## Execute every notebook headlessly, in place (needs pulled checkpoints)
	uv run jupyter nbconvert --to notebook --execute --inplace $(or $(NB),$(NOTEBOOKS))

scripts: ## Run every per-model script under single/ (OBRIAN_DEVICE=auto|cpu|mps|cuda[:N])
	@fail=0; for f in $$(find single -name '*.py' | sort); do \
		uv run python "$$f" || { echo "FAILED: $$f"; fail=1; }; \
	done; exit $$fail
