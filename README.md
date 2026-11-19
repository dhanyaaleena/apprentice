# Learning support agent

A customer support agent for a fictional bank that gets more accurate and cheaper the longer it runs.
See [PLAN.md](PLAN.md) for the design and the day-by-day build.

## Setup

```bash
make setup     # uv sync
make test      # unit tests, no API calls
make smoke     # one real API call; needs ANTHROPIC_API_KEY in .env
```

Put your API key in `.env` (copy `.env.example`). It is gitignored; the Makefile loads it.

Results and charts will go here once the experiments run (PLAN.md, Day 26).
