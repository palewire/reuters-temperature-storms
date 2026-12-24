.DEFAULT_GOAL := help
UV ?= uv

ENV_FILE := $(or $(UV_ENV_FILE),.env)
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
ENV_FILE_ESCAPED := $(subst $(SPACE),\$(SPACE),$(ENV_FILE))
# uv stops when UV_ENV_FILE names a missing file (common in a fresh worktree),
# so skip dotenv loading only when the file uv would read does not exist.
RUN = $(UV) run $(if $(wildcard $(ENV_FILE_ESCAPED)),,--no-env-file)

.PHONY: help bootstrap prune-worktrees link-skills run check verify diff-check lint format-check type-check dependency-check workflow-check suppression-check manifest-check test hooks build package-check

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "%-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

bootstrap: ## Prepare this checkout and install locked dependencies
	python3 scripts/worktree_bootstrap.py --uv "$(UV)"
	$(RUN) pre-commit install
	$(MAKE) link-skills

link-skills: ## Link .claude/skills to .github/skills so Claude Code finds the project skills
	@if [ -e .claude/skills ] && [ ! -L .claude/skills ]; then \
		echo ".claude/skills is a real folder, not a link. Move it aside first (keep any skills you wrote there), then run make link-skills again." >&2; \
		exit 1; \
	fi
	mkdir -p .claude
	ln -sfn ../.github/skills .claude/skills

prune-worktrees: ## List finished worktrees that are safe to remove (ARGS=--apply removes them)
	python3 scripts/worktree_prune.py $(ARGS)

run: ## Run any command in the project environment, for example: make run ARGS="pytest -x"
	$(RUN) $(ARGS)

check: diff-check lint format-check type-check dependency-check workflow-check suppression-check ## Run fast, non-mutating code checks

verify: check test manifest-check package-check ## Run all local CI checks

diff-check: ## Check the diff for whitespace errors
	git diff --check

lint: ## Check code with Ruff
	$(RUN) ruff check .

format-check: ## Check formatting with Ruff
	$(RUN) ruff format --check .

type-check: ## Check static types with ty
	$(RUN) ty check

dependency-check: ## Check dependency declarations with Deptry
	$(RUN) deptry .

workflow-check: ## Audit GitHub Actions workflows with Zizmor
	$(RUN) zizmor .github/workflows

suppression-check: ## Fail if lint or type-check suppressions grew past the baseline
	$(RUN) python scripts/check_suppression_inventory.py

manifest-check: ## Check source distribution contents
	$(RUN) check-manifest

test: ## Run tests
	$(RUN) --group test pytest

hooks: ## Run all pre-commit hooks (may modify files)
	$(RUN) pre-commit run --all-files

build: ## Build and check the distributions
	$(UV) build --clear
	$(RUN) twine check dist/*
	$(RUN) python scripts/check_release_artifacts.py dist

package-check: build ## Build, install and smoke-test the wheel
	@set -e; temp_dir=$$(mktemp -d); trap 'rm -rf "$$temp_dir"' EXIT; \
	$(UV) venv "$$temp_dir/venv"; \
	$(UV) pip install --python "$$temp_dir/venv/bin/python" dist/*.whl; \
	cd "$$temp_dir" && "$$temp_dir/venv/bin/rts" --help; \
	"$$temp_dir/venv/bin/python" -c 'from reuters_temperature_storms import load_name_library; assert len(load_name_library().entries) == 2380'
