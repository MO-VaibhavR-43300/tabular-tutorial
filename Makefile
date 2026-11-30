PY ?= .venv/bin/python
BIN ?= .venv/bin

.PHONY: check build test lint format mini-checkpoint

# Everything the pre-commit hook runs: generated files fresh, solutions pass their tests, lint + format clean.
check:
	$(PY) exercises/build.py --check
	$(BIN)/pytest exercises/ -q
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

build:
	$(PY) exercises/build.py

test:
	$(BIN)/pytest exercises/ -q

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

# Pretrains the Part 3 mini checkpoint (weights/our_mini_tabpfn.pt): 3000 steps, fixed seed, ~15 min on MPS.
mini-checkpoint:
	$(PY) -m tfs.train_mini 3000

# Apply the formatter and the safe lint fixes (edit master.py, then `make format build`).
format:
	$(BIN)/ruff format .
	$(BIN)/ruff check . --fix
