.PHONY: help install install-dev install-system-dependencies format format-check lint lint-fix type-check deadcode import-layers static-checks all clean test test-unit test-component test-docs docs docs-serve pyenv-lock test-pyenv

PACKAGE = opendatasci
RUFF_PATHS = $(PACKAGE) examples

help:
	@echo "Available targets:"
	@echo "  install        Install package in production mode (EXTRAS=\"anthropic aws ...\")"
	@echo "  install-dev    Install package with dev dependencies (EXTRAS=\"aws gcp\")"
	@echo "  install-system-dependencies Install system-level dependencies required by sandbox-runtime (SRT)"
	@echo "  pyenv-lock     Re-resolve the managed Python environment's lock files"
	@echo "  test-pyenv     Install the lock files for real (slow, needs network)"
	@echo "  format         Run ruff formatter (writes)"
	@echo "  format-check   Run ruff formatter in check mode (read-only)"
	@echo "  lint           Run ruff linter"
	@echo "  lint-fix       Run ruff linter with auto-fix"
	@echo "  type-check     Run mypy type checker"
	@echo "  deadcode       Find dead code with vulture (60%% confidence)"
	@echo "  import-layers  Check that modules import only from the layers below them"
	@echo "  static-checks  Run format-check, lint, type-check, and import-layers"
	@echo "  all            Format, lint-fix, and type-check (writes)"
	@echo "  test           Run all tests (unit + component)"
	@echo "  test-unit      Run unit tests only"
	@echo "  test-component       Run component tests only"
	@echo "  docs           Build documentation to site/"
	@echo "  docs-serve     Serve documentation locally with live-reload"
	@echo "  clean          Remove build artifacts and caches"

EXTRAS ?=
_extra_flags = $(foreach e,$(EXTRAS),--extra $(e))

install:
	uv sync --no-dev $(_extra_flags)

install-dev:
	uv sync --extra anthropic --extra gemini --extra azure --extra ollama --extra a2a $(_extra_flags)

# sandbox-runtime (SRT) relies on native OS sandboxing binaries.
# macOS needs ripgrep; Linux also needs bubblewrap and socat.
install-system-dependencies:
	@if [ "$$(uname)" = "Darwin" ]; then \
		echo "Installing macOS system deps for SRT (ripgrep)..."; \
		brew install ripgrep; \
	elif [ "$$(uname)" = "Linux" ]; then \
		echo "Installing Linux system deps for SRT (bubblewrap socat ripgrep)..."; \
		if command -v apt-get >/dev/null 2>&1; then \
			sudo apt-get install -y bubblewrap socat ripgrep; \
		elif command -v dnf >/dev/null 2>&1; then \
			sudo dnf install -y bubblewrap socat ripgrep; \
		elif command -v pacman >/dev/null 2>&1; then \
			sudo pacman -S --noconfirm bubblewrap socat ripgrep; \
		else \
			echo "Unsupported package manager. Install bubblewrap, socat, and ripgrep manually."; \
			exit 1; \
		fi; \
	else \
		echo "Unsupported platform: $$(uname)"; \
		exit 1; \
	fi

format:
	uv run ruff format $(RUFF_PATHS)

format-check:
	uv run ruff format --check $(RUFF_PATHS)

lint:
	uv run ruff check $(RUFF_PATHS)

lint-fix:
	uv run ruff check --fix $(RUFF_PATHS)

type-check:
	uv run mypy $(PACKAGE)

deadcode:
	uv run vulture $(PACKAGE) --min-confidence 60

import-layers:
	uv run lint-imports

static-checks: format-check lint type-check import-layers

# The managed Python environment's lock files, for OpenDataSci's Python on every platform.
PYENV_LOCKS = $(PACKAGE)/python_env/locks
PYENV_COMPILE = uv pip compile --universal --python-version 3.12 --only-binary :all: --upgrade --quiet

pyenv-lock:
	$(PYENV_COMPILE) $(PYENV_LOCKS)/base.in -o $(PYENV_LOCKS)/base.txt
	$(PYENV_COMPILE) $(PYENV_LOCKS)/base.in $(PYENV_LOCKS)/deep-learning.in -o $(PYENV_LOCKS)/deep-learning.txt

test-pyenv:
	uv run pytest tests/pyenv

all: format lint-fix type-check

test: test-unit test-component test-docs

test-unit:
	uv run pytest tests/unit -n auto --cov=$(PACKAGE) --cov-report=term-missing --cov-report=html:coverage/unit --cov-report=xml:coverage/unit.xml --junitxml=coverage/unit-junit.xml -o junit_family=legacy

test-component:
	uv run pytest tests/component -n auto --cov=$(PACKAGE) --cov-report=term-missing --cov-report=html:coverage/component --cov-report=xml:coverage/component.xml --junitxml=coverage/component-junit.xml -o junit_family=legacy

test-docs:
	uv run pytest tests/docs -n auto

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf site/
	rm -rf .uv-cache/
	rm -rf .benchmarks/
	rm -rf coverage/
	rm -f .coverage .coverage.*
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

docs:
	uv run mkdocs build --strict -f mkdocs.yaml

docs-serve:
	uv run mkdocs serve -f mkdocs.yaml
