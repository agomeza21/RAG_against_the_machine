DEBUGGER=-m pdb

RUN=uv run
PYTHON=$(RUN) python

TOCLEAN=.mypy_cache .pytest_cache

MYPYFLAGS=--warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

.PHONY: all install run debug clean lint lint-strict

.SILENT: all install run debug clean lint lint-strict

all: run

install:
	uv sync

run:
	$(PYTHON) -m src

debug:
	$(PYTHON) $(DEBUGGER) -m src

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf $(TOCLEAN)

lint:
	$(RUN) flake8 .
	$(RUN) mypy . $(MYPYFLAGS)

lint-strict:
	$(RUN) flake8 .
	$(RUN) mypy . --strict