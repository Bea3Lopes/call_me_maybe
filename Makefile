UV = uv
PYTHON	 = python3
VENV	 = .venv
MODULE	 = src

# Mandatory mypy flags
MYPY_FLAGS	 = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
                --disallow-untyped-defs --check-untyped-defs


all: install

install:
	@echo "Installing project dependencies..."
	@UV_CACHE_DIR=/sgoinfre/besoares/.cache/uv $(UV) sync

run: install
	@echo "Running function calling..."
	@HF_HOME=/sgoinfre/besoares/.cache/huggingface $(UV) run $(PYTHON) -m $(MODULE)

debug: install
	@echo "Starting debugger..."
	@$(UV) run $(PYTHON) -m pdb -m $(MODULE)

clean:
	@echo "Cleaning up environment and caches..."
	@rm -rf $(VENV)
	@rm -rf .mypy_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".mypy_cache" -exec rm -rf {} +

# Mandatory lint flags
lint: install
	@echo "Executing flake8..."
	@$(UV) run flake8 src --exclude=__pycache__
	@echo "Executing mypy with mandatory flags..."
	@$(UV) run mypy $(MYPY_FLAGS) src

.PHONY: all install run debug clean lint
