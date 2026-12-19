PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),.venv/bin/python,python))

.PHONY: help lint test-unit test

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort

lint:  ## ruff (rules in pyproject.toml)
	$(PYTHON) -m ruff check .

test-unit:  ## fast tests (no ML stack needed)
	$(PYTHON) -m pytest -q -m "not slow and not gpu"

test:  ## all tests except gpu
	$(PYTHON) -m pytest -q -m "not gpu"
