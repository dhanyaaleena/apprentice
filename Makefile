.PHONY: setup lint fmt test smoke simulate eval train rollback report

ARM ?= frozen
V ?=

setup:  ## install dependencies into .venv
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

test:  ## unit tests; never call a model API
	uv run pytest

smoke:  ## Day 1 check: one real API call, then the same call again from the cache
	uv run python -m llm.smoke

simulate:  ## Day 7
	@echo "simulate: not implemented yet (PLAN.md Day 7)"; exit 1

eval:  ## Day 6: make eval ARM=frozen
	@echo "eval ARM=$(ARM): not implemented yet (PLAN.md Day 6)"; exit 1

train:  ## Day 16-18
	@echo "train: not implemented yet (PLAN.md Day 16)"; exit 1

rollback:  ## Day 11: make rollback V=12
	@echo "rollback V=$(V): not implemented yet (PLAN.md Day 11)"; exit 1

report:  ## Day 10
	@echo "report: not implemented yet (PLAN.md Day 10)"; exit 1
