.PHONY: demo-video router-reference site publish canary-check analysis ablation-labels compare exam-rescore dev-haiku deploy-gate router augment study-push study-pull finetune-push finetune-status finetune-pull baseline train-sets examples-dev rules-dev gate-dev memory setup lint fmt test smoke ui data splits policies review-seed classify-dev answer-dev calibrate judge judge-agreement simulate eval train rollback report

# Load secrets (ANTHROPIC_API_KEY) from .env if it exists, and pass them to every command.
-include .env
export

# Use uv from PATH, or the pip --user install if PATH doesn't have it.
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/Library/Python/3.12/bin/uv)

ARM ?= frozen
V ?=

setup:  ## install dependencies into .venv
	$(UV) sync

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:  ## unit tests; never call a model API
	$(UV) run pytest

smoke:  ## Day 1 check: one real API call, then the same call again from the cache
	$(UV) run python -m llm.smoke

data:  ## Day 2: download Banking77 (checksum-pinned) into data/raw/
	$(UV) run python -c "from sim.banking77 import download; download()"

splits:  ## Day 2: build data/splits/splits.json and check it against PLAN.md
	$(UV) run python -m sim.splits

policies:  ## Day 3: render data/policies/v1, v2, index.json and data/policy_actions.yaml
	$(UV) run python -m policy.build

LIMIT ?= 0
MODEL ?=
BUDGET ?=
ifneq ($(BUDGET),)
export BUDGET_USD := $(BUDGET)
endif
classify-dev:  ## Day 4: classify the 200 canary dev tickets and trace each (LIMIT=5 to try a few)
	$(UV) run python -m agent.run_dev --limit $(LIMIT) $(if $(MODEL),--model $(MODEL))

answer-dev:  ## Day 5: classify, reply and act on canary dev tickets (LIMIT=50 for a sample)
	$(UV) run python -m agent.run_dev --replies --limit $(LIMIT) $(if $(MODEL),--model $(MODEL))

CAL_N ?= 400
calibrate:  ## Day 6: fit confidence calibration on dev tickets (CAL_N=400), check on canary
	$(UV) run python -m agent.run_calibrate --n $(CAL_N) $(if $(MODEL),--model $(MODEL))

RUN ?=
judge:  ## Day 9: the judge grades sampled replies of a simulation run (default: the newest)
	$(UV) run python -m eval.run_judge $(if $(RUN),--run $(RUN))

judge-agreement:  ## judge vs your hand grades (Review tab -> Grade replies)
	$(UV) run python -m eval.run_judge --agreement

N ?= 20
review-seed:  ## add N practice tickets to the Review tab: make review-seed N=20
	$(UV) run python -m review.practice --n $(N)

ui:  ## local dashboard: costs from runs/, progress from PLAN.md
	$(UV) run python -m ui.server

DEMO_URL ?= https://larkspur-apprentice.netlify.app/
VOICE ?= Samantha
demo-video:  ## narrated dashboard tour -> media/larkspur-demo.mp4 (macOS, Chrome, Node; free)
	cd scripts/demo && { [ -d node_modules ] || npm install --silent; }
	$(UV) run python scripts/demo/voice.py media/demo-build "$(VOICE)"
	cd scripts/demo && node record.mjs "$(DEMO_URL)" ../../media/demo-build
	$(UV) run python scripts/demo/build.py media/demo-build media/larkspur-demo.mp4

site:  ## read-only snapshot of the dashboard in site/, for static hosting
	$(UV) run python -m ui.export --out site

publish: site  ## deploy site/ to Netlify (run `npx netlify login` once first)
	npx -y netlify deploy --dir site --prod --no-build

PER_WEEK ?= 0
WEEKS ?= 0
simulate:  ## Day 7: run an arm through the 8-week stream: make simulate ARM=frozen PER_WEEK=100
	$(UV) run python -m sim.runner --arm $(ARM) --per-week $(PER_WEEK) --weeks $(WEEKS) $(if $(HUMAN),--human) $(if $(NO_EXAM),--no-exam) $(if $(SEED),--seed $(SEED)) $(if $(TAG),--tag $(TAG))

eval:  ## Day 6: score an arm on the 1,000-ticket weekly eval sample: make eval ARM=frozen
	$(UV) run python -m eval.run_eval --arm $(ARM) $(if $(MODEL),--model $(MODEL)) --limit $(LIMIT)

train-sets:  ## Day 16: weekly training sets from a simulation run (no API calls): make train-sets [RUN=…]
	$(UV) run python -m small_model.run_dataset $(if $(RUN),--run $(RUN))

baseline:  ## Day 17: embeddings + logistic regression per weekly training set (local, free): make baseline [RUN=…]
	$(UV) run python -m small_model.run_baseline $(if $(RUN),--run $(RUN))

finetune-push:  ## Day 18: upload training sets to a private Kaggle dataset and start the GPU notebook
	$(UV) run python -m small_model.finetune push $(if $(RUN),--run $(RUN))

canary-check:  ## Day 25: CI canary check (50 canary tickets, fails below 70%; skips without an API key)
	$(UV) run python -m eval.canary_check

analysis:  ## Day 24: every write-up number with bootstrap CIs (docs/results/summary.json) and charts
	$(UV) run python -m eval.analysis

router-reference:  ## the router fix: arm C's threshold against Haiku with memory (local, free)
	$(UV) run python -m eval.router_reference

ablation-labels:  ## Day 23: the slow loop with reviewer labels only vs + Haiku labels (local, free)
	$(UV) run python -m eval.ablation_labels

compare:  ## Days 22/24: arms A, B and C per week, paired tests on the same tickets (local, free)
	$(UV) run python -m eval.compare_arms $(if $(SIZE),--size $(SIZE)) $(if $(SEEDS),--seeds "$(SEEDS)")

exam-rescore:  ## Re-score a run's weekly exam with the agent as it stood each exam week: make exam-rescore RUN=…
	$(UV) run python -m eval.rescore_exam --run $(RUN)

dev-haiku:  ## Day 20: Haiku classifies the dev tickets it hasn't answered yet (~$0.19)
	$(UV) run python -m small_model.run_dev_haiku

deploy-gate:  ## Day 20: walk the weekly small models through the deploy gate; model cards (local, free)
	$(UV) run python -m small_model.run_deploy_gate $(if $(RUN),--run $(RUN)) $(if $(MODEL),--model $(MODEL))

router:  ## Day 19: temperature scaling, thresholds, coverage and routed accuracy per week (local, free)
	$(UV) run python -m small_model.run_router $(if $(RUN),--run $(RUN))

augment:  ## Fine-tuning run 2: Haiku rewords week-8 reviewer-labelled training messages (~$0.15)
	$(UV) run python -m small_model.augment $(if $(RUN),--run $(RUN)) $(if $(WEEK),--week $(WEEK))

study-push:  ## Fine-tuning study on Kaggle: make study-push STUDY=learning_curve
	$(UV) run python -m small_model.study push $(if $(STUDY),--study $(STUDY))

study-pull:  ## Score a finished study on the dev tickets and write its findings
	$(UV) run python -m small_model.study pull $(if $(STUDY),--study $(STUDY))

finetune-status:  ## Day 18: is the Kaggle notebook still running?
	$(UV) run python -m small_model.finetune status

finetune-pull:  ## Day 18: download the logits, score against the baseline, write the decision
	$(UV) run python -m small_model.finetune pull $(if $(RUN),--run $(RUN))

train:  ## Day 17-18
	@echo "train: not implemented yet (PLAN.md Day 17)"; exit 1

examples-dev:  ## Day 12: dev accuracy with vs without the 5 most similar corrections
	$(UV) run python -m memory.run_examples

rules-dev:  ## Day 13: rules from weeks 1-2 mix-ups; dev accuracy and prompt tokens per version
	$(UV) run python -m memory.run_rules

gate-dev:  ## Day 14: the regression gate on Day 13's memory (v2 with rules vs live v1)
	$(UV) run python -m memory.run_gate

memory:  ## Day 11: list a run's memory versions and pointer history: make memory RUN=…
	$(UV) run python -m memory.cli list $(if $(RUN),--run $(RUN))

rollback:  ## Day 11: make a run's memory version V live again: make rollback RUN=… V=12
	$(UV) run python -m memory.cli rollback $(if $(RUN),--run $(RUN)) $(if $(V),--version $(V))

report:  ## Day 10: every metric per week for a simulation run (default: newest): make report RUN=…
	$(UV) run python -m eval.report $(if $(RUN),--run $(RUN))
