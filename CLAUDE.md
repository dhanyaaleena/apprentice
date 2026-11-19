# CLAUDE.md

The plan is `PLAN.md`. Work one day at a time, one checklist item at a time; each
"Done when" line is the acceptance test. Ask before adding a dependency the plan
doesn't name.

## Tooling

- Python 3.11+, managed with `uv`. Run everything through `uv run` or the Makefile.
- `make lint` (ruff check + format check) and `make test` (pytest) must pass before an item is done.
- Packages live under `src/`; add each new package to `[tool.hatch.build.targets.wheel]` in `pyproject.toml`.

## Rules

- **Metrics come from run files only.** Every run writes a trace per ticket under `runs/<run_id>/`; all
  metrics are computed from those files, never from memory or console logs.
- **Unit tests never call a model API.** Use a fake client (see `tests/test_client.py`). Real calls
  happen only in `make smoke`, `make simulate` and `make eval`.
- **Versions are never edited in place.** Memory (`memory/v{n}.json`), small models and training sets
  are written once; a new version is a new file. The live version is a pointer file.
- **All model calls go through `llm.client.LLMClient`.** It handles the response cache, retries,
  and token and cost accounting. Model IDs and prices live only in `config/models.yaml`, addressed by
  role (`agent`, `cheap_reply`, `rule_writer`, `judge`).
- Run settings (review rate, caps, thresholds, seeds) live in `config/run.yaml`, not in code.
- Data splits are deterministic and their IDs are committed.
