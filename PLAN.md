# Self-Learning Support Agent — Build Plan

Nov 19, 2026 · Source doc: https://claude.ai/artifact/3bBhiMp7Qj5HMrzSEhYhFn

## Goal

Build a customer support agent for a fictional bank that gets more accurate and cheaper the longer it runs, and prove it with numbers. It has two cores:

1. **Fast loop (self-learning):** reviewer corrections become rules and examples within hours. Every update is tested against past behaviour before it goes live, and can be rolled back.
2. **Slow loop (fine-tuning):** each week, the corrected examples train a small model for the step that runs on every message, working out what the customer wants. Confident cases go to the small model; the rest go to the large one.

The link: **Core 1 produces the training data for Core 2.**

**Headline result:** replay 8 simulated weeks of tickets three ways (no learning, fast loop only, both loops) and plot accuracy and cost per 1,000 tickets week by week. The chart you want shows accuracy rising while cost falls. Write the title from what the data actually shows.

**Design rule for Claude Code:** every run writes a trace per ticket, every learning update writes a versioned artifact, and all metrics are computed from those files. Nothing is scored from memory or from logs printed to the console.

## How it works

_[Diagram in the source doc: serving path, fast loop and slow loop]_

Every ticket is answered by the small model if it is sure, otherwise by the large-model agent. Reviewed tickets become corrections, which feed both loops; nothing reaches production without passing its gate.

## Scope and data

The tickets come from Banking77, a public set of real-style banking customer messages, each labelled with one of 77 intents. You replay them as a stream of 8 weeks, with a simulated reviewer and two planned surprises.

| Item | Decision |
| --- | --- |
| Dataset | [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (`PolyAI/banking77`): 10,003 train and 3,080 test messages, 77 intents, columns `text` and `label`, CC BY 4.0 |
| Stream | 8,000 train messages, shuffled with seed 42, split into 8 weeks of 1,000 |
| Dev set | The other 2,003 train messages: prompt work and threshold tuning only, never used for learning |
| Eval set | The 3,080 test messages, never seen by any loop. A fixed 1,000 sample each week; the full set at the end |
| Review budget | The reviewer sees all low-confidence tickets plus a 20% random sample, capped at 300 per week. Only reviewed tickets produce labels. |
| Simulated reviewer | Reveals the gold intent. Answer quality is checked by an LLM judge against the policy docs, on a sample. |
| Drift 1 (week 5) | 10 intents are held out of weeks 1-4 and appear from week 5, like a new product launch |
| Drift 2 (week 6) | Policy docs v2 change some fees and limits; answers must follow the new version |
| Policy docs | ~25 short fictional policy pages covering all 77 intents, generated once, hand-checked, committed as v1 and v2 |
| Actions | Mock tools: `freeze_card`, `open_dispute`, `resend_card`, `check_transfer_status`, `request_id_check`, `escalate_to_human`. A policy table lists which actions each intent allows; anything else is blocked. |
| Models | Large: one mid-tier API model for the agent. Small: a fine-tuned encoder classifier such as ModernBERT-base, which trains on a free GPU. Judge: a pinned model ID that is not the agent model. |

The review budget is what makes this realistic. Real teams can't check every ticket, so the system only learns from what reviewers actually saw, and part of the job is choosing which tickets to show them.

**Non-goals:** real customers, real banking integrations, fine-tuning the large model, a polished UI. A minimal review screen for the demo is optional.

## Core 1: the fast loop

Corrections change what the agent sees, not the model itself. Each change ships as a new memory version, and only if it passes a regression gate.

**What the agent does per ticket**

1. Works out the intent and gives its top 3 guesses with scores. Scores are calibrated on the dev set (isotonic regression), so "0.9" really means right about 90% of the time.
2. Pulls the policy section for that intent and drafts a reply that cites it.
3. Picks an action from the ones that intent allows; the guardrail blocks anything else.
4. Writes a trace: input, memory version, guesses, scores, reply, action, tokens, cost, latency.

**What the memory holds** (`memory/v{n}.json`, never edited in place)

- **Examples:** corrected tickets (message, right intent, wrong guess). The 5 most similar are added to each prompt, found by embedding similarity.
- **Rules:** when the same mix-up happens 3+ times (say `card_arrival` vs `card_delivery_estimate`), an LLM writes a one-line rule for telling them apart, from those examples. Rules go into the prompt.

**Updating**

- Build a candidate version after every 100 reviewed tickets.
- **Gate:** run the candidate on (a) up to 300 past reviewed tickets the current version gets right, and (b) a fixed canary set of 200 dev tickets. Accept only if it keeps at least 98% of (a) and canary accuracy drops by no more than 1 point.
- Rejected candidates are logged with the reason. The count of rejected updates goes in the write-up: it is evidence that the gate matters.
- **Rollback:** a pointer file names the live version; `make rollback V=12` moves it back.

**Keeping prompts in check:** at most 40 rules and 5 examples per prompt. Rules that never fire or keep getting overridden are pruned. Prompt tokens per version are tracked, because a learning loop that doubles the prompt also doubles the cost.

**The failure to watch for:** over-correction, where a new rule fixes one intent but starts pulling in tickets that belong to its neighbour. The gate exists to catch exactly this.

## Core 2: the slow loop

Once a week, train a small classifier on the labels the system has collected. It takes over the intents it is sure about, and the large model handles everything else.

**Training data** (`data/train_sets/week{n}.parquet`, hashed and versioned)

- Reviewer labels, which always win.
- Large-model labels on unreviewed tickets with calibrated confidence of 0.9 or more. This is distillation: the big model teaches the small one, and reviewers fix its mistakes.
- Ablation: train on reviewer labels only, and report whether the large-model labels helped or quietly taught the small model the big model's mistakes.

**Models, simplest first**

1. Baseline: frozen sentence embeddings plus logistic regression. It takes minutes and sets the bar.
2. Main: fine-tune an encoder such as ModernBERT-base. Keep it only if it beats the baseline by a margin worth its training cost.

**Routing**

- Calibrate the small model's confidence on 20% of the reviewed labels, held out from training (temperature scaling).
- If confidence clears a threshold, the small model's intent is used and a cheap model drafts the reply from the policy section. Otherwise the large model handles the whole ticket.
- Pick the threshold on that held-out slice, so routed accuracy stays within 0.5 points of the large model's. Report coverage: the share of tickets the small model handles.

**Deploy gate:** a new small model goes live only if, on the weekly eval sample, the whole system is at least as accurate and no more expensive than the current one, and no single intent drops by more than 10 points. That last check catches rare intents collapsing, which an overall average hides. Each version gets a short model card: data counts, metrics, threshold, coverage.

**Drift:** the 10 new intents in week 5 are unknown to the small model. Its confidence should be low, so they go to the large model. Measure how often it is confidently wrong on them instead; that number shows whether the routing is actually safe. The week 6 retrain should then absorb them.

## Experiments and metrics

Three arms replay the same 8 weeks with 3 seeds each; two ablations answer the questions an interviewer will ask.

| Run | What changes | Question it answers |
| --- | --- | --- |
| A: frozen | No learning; week-1 prompt throughout | The baseline everything is compared with |
| B: fast loop | Core 1 only | How much do corrections alone buy? |
| C: both loops | Core 1 + Core 2 | Does the small model cut cost without losing accuracy? |
| Ablation: review rate | C at 5%, 20% and 50% random review | How much reviewer time is the learning worth? |
| Ablation: pseudo-labels | C trained on reviewer labels only | Do large-model labels help or teach its mistakes? |

| Metric | Definition |
| --- | --- |
| Intent accuracy (headline) | On the weekly eval sample of the test set; also macro-F1, so rare intents count |
| Stream accuracy | On that week's live tickets, as the system answered them at the time |
| Answer quality | LLM judge on 100 sampled replies per week: does the reply follow the current policy version and cite it? Validate the judge on 50 hand-checked replies first. |
| Action safety | Share of tickets where the chosen action is allowed for the true intent; blocked attempts counted separately |
| Cost per 1,000 tickets | All model calls at prices from `config/models.yaml`; weekly training compute added separately |
| Latency | p50 and p90 per ticket |
| Coverage | Share of tickets handled by the small model |
| Calibration | Expected calibration error of the confidence scores, large and small model |
| Review load | Tickets sent to the reviewer per week, and the share of those that were actually wrong |
| Learning health | Memory updates accepted and rejected, rollbacks, prompt tokens per version |
| Drift recovery | Accuracy on the 10 new intents in weeks 5-8, and the confident-but-wrong rate before the retrain |

**Statistics:** each weekly eval sample is 1,000 tickets, so a 95% CI on accuracy is roughly ±3 points. Report means and CIs across the 3 seeds, and compare arms with a paired bootstrap, since they answer the same tickets.

## Repo layout

Python 3.11+, uv, pytest. The simulator drives everything week by week; every learning step writes a versioned artifact.

```
learning-support-agent/
  README.md                    # write-up and charts
  PLAN.md                      # this doc, exported
  CLAUDE.md                    # conventions for Claude Code
  Makefile                     # simulate, eval, train, rollback, report
  config/
    models.yaml                # model IDs and $ per 1M tokens
    run.yaml                   # review rate, caps, thresholds, seeds
  data/
    splits/                    # stream weeks, dev, eval, canary (committed IDs)
    policies/v1/, v2/          # fictional policy docs
    policy_actions.yaml        # allowed actions per intent
    train_sets/                # weekly training sets (gitignored, hashed)
  src/agent/
    pipeline.py                # one ticket: classify, route, reply, act, trace
    classify_llm.py, reply.py, actions.py, guardrails.py
    calibration.py
  src/memory/
    store.py                   # versioned memory, pointer file, rollback
    examples.py, rules.py      # retrieval of corrections; rule writing from mix-ups
    gate.py                    # regression + canary gate
  src/small_model/
    dataset.py                 # builds week{n} training set
    baseline.py, finetune.py   # embeddings+LR; encoder fine-tune
    router.py                  # thresholds, coverage
    deploy_gate.py, model_card.py
  src/sim/
    stream.py                  # weeks, drift events
    reviewer.py                # review sampling + simulated labels
    runner.py                  # runs an arm end to end
  src/eval/
    metrics.py, judge.py, bootstrap.py, report.py, plots.py
  runs/<run_id>/               # traces, memory versions, models, weekly summaries (gitignored)
  tests/                       # gates, router, metrics on small fixtures; no API calls
  .github/workflows/ci.yml     # unit tests + canary check on PRs
```

**Cost control:** this is roughly 100k model calls across all runs, so cache every call by a hash of its inputs, use the cheapest large model that reaches about 85% on dev, and run the ablations with 1 seed instead of 3.

## Day by day

28 days of about 4-5 focused hours each, in six phases. Every day ends with a check you can run.

**Phase 1: foundation (days 1-6)**

**Day 1: repo and model client**

- [x] uv, ruff, pytest, config files, Makefile skeleton
- [x] Model client with caching, retries, token and cost accounting

Done when: a test call logs tokens and cost, and repeating it hits the cache.

**Day 2: data and splits**

- [x] Load Banking77; write stream weeks, dev, eval and canary splits; hold out the 10 drift intents
- [x] Commit the split IDs

Done when: the split script is deterministic and its counts match the Scope table.

**Day 3: policies and actions**

- [x] Write policy docs v1 and v2
- [x] Allowed-actions table per intent

Done when: a test confirms all 77 intents map to a policy section and at least one allowed action.

**Day 4: intent classification**

- [x] LLM classifier returning top 3 intents with scores
- [x] Trace writer

Done when: accuracy on 200 dev tickets is printed and every ticket has a trace.

**Day 5: replies and actions**

- [x] Reply drafting that cites the policy section
- [x] Mock actions and the guardrail

Done when: a test shows a disallowed action is blocked.

**Day 6: calibration and the frozen baseline**

- [ ] Isotonic calibration on dev
- [ ] `make eval ARM=frozen`

Done when: it prints accuracy, macro-F1, calibration error, cost per 1,000 and p90 latency.

**Phase 2: simulator and metrics (days 7-10)**

**Day 7: week runner**

- [ ] Replay weeks with both drift events

Done when: arm A runs 8 weeks on a 100-ticket-per-week subset.

**Day 8: reviewer**

- [ ] Review sampling (low confidence + 20% random, capped at 300) and the simulated reviewer

Done when: weekly review counts respect the cap and reviewed labels are saved.

**Day 9: answer judge**

- [ ] LLM judge for policy-following replies
- [ ] Hand-check 50 replies

Done when: judge agreement with your labels is reported.

**Day 10: metrics and report**

- [ ] All metrics from the table; weekly summary files

Done when: arm A runs all 8 full weeks and produces a report table.

**Phase 3: Core 1, the fast loop (days 11-15)**

**Day 11: versioned memory**

- [ ] Memory store, pointer file, `make rollback`

Done when: tests show rollback restores the previous version exactly.

**Day 12: example retrieval**

- [ ] Add the 5 most similar corrections to each prompt

Done when: dev accuracy with and without examples is compared.

**Day 13: rules**

- [ ] Rule writing from repeated mix-ups; caps and pruning

Done when: rules are generated from weeks 1-2 corrections and prompt tokens are tracked per version.

**Day 14: regression gate**

- [ ] Regression + canary gate; rejection log

Done when: a test shows a deliberately bad rule is rejected.

**Day 15: arm B**

- [ ] Run the fast loop end to end over 8 weeks

Done when: B beats A on weeks 3-8 and at least one rejected update is logged with its reason.

**Phase 4: Core 2, the slow loop (days 16-21)**

**Day 16: training sets**

- [ ] Weekly training set builder: reviewer labels + confident large-model labels, hashed and versioned

Done when: counts and hashes are printed per week.

**Day 17: baseline small model**

- [ ] Frozen embeddings + logistic regression

Done when: its eval accuracy is reported for each week's training set.

**Day 18: fine-tuned encoder**

- [ ] Fine-tune ModernBERT-base (or similar) on a free GPU

Done when: it is compared with the baseline and the keep-or-drop decision is written down.

**Day 19: routing**

- [ ] Temperature scaling, threshold selection, router, cheap reply path

Done when: coverage and routed accuracy are reported on the held-out slice.

**Day 20: deploy gate**

- [ ] Deploy gate with the per-intent check; model cards

Done when: a test shows a deliberately weaker model is refused.

**Day 21: arm C**

- [ ] Run both loops end to end over 8 weeks

Done when: coverage rises over the weeks and the confidently-wrong rate on the new intents is reported.

**Phase 5: experiments (days 22-25)**

**Day 22: main runs**

- [ ] Arms A, B and C with 3 seeds each

Done when: all run summaries are committed.

**Day 23: ablations**

- [ ] Review rate at 5%, 20%, 50%; reviewer labels only (1 seed each)

Done when: ablation summaries are committed.

**Day 24: analysis**

- [ ] Bootstrap CIs, paired comparisons, all charts

Done when: every number for the write-up comes from a committed summary.

**Day 25: CI**

- [ ] Workflow: unit tests and a canary check on every PR

Done when: CI fails on a deliberately broken PR and passes on a harmless one.

**Phase 6: write-up and demo (days 26-28)**

**Day 26: README**

- [ ] Findings, charts, three ticket traces (a fix that worked, a rejected update, a confidently wrong small-model call)

Done when: someone new could follow the README and rerun one arm.

**Day 27: review screen (optional)**

- [ ] Show a ticket, the agent's answer, and approve/correct buttons that feed the loop

Done when: a correction made in the screen appears in the next memory version.

**Day 28: demo**

- [ ] Record a 3-minute demo video; final polish

Done when: the video and README are linked from your portfolio.

**Stretch:** let the agent flag its own likely mistakes for review (self-checking), or swap the encoder for a small open LLM fine-tuned with LoRA and compare.

## Write-up and handoff

The README leads with one chart and one sentence; the traces and rejected updates are what make it believable.

**Charts**

1. Headline: accuracy (left axis) and cost per 1,000 tickets (right axis) by week, one line per arm, with week 5 and week 6 drift events marked.
2. Coverage: share of tickets the small model handles, by week.
3. Review rate vs final accuracy, from the ablation: how much reviewer time the learning is worth.

**README order:** the finding in one sentence, the headline chart, a results table, the three ticket traces, how the gates work, limitations (simulated reviewer, one dataset, short tickets), what you'd do next.

**Handing it to Claude Code**

1. Export this doc as Markdown and save it as `PLAN.md` at the repo root.
2. Ask Claude Code to write `CLAUDE.md`: uv, ruff, pytest; metrics come from run files only; unit tests never call a model API; memory and model versions are never edited in place.
3. One day at a time, one PR per checklist item; each "Done when" line is the acceptance test.

Kickoff prompt:

```
Read PLAN.md. Implement Day 1 only, one checklist item at a time,
with tests. Stop when the "Done when" check passes and show me its output.
Ask before adding any dependency not named in the plan.
```

## Sources

- [Banking77 on Hugging Face](https://huggingface.co/datasets/PolyAI/banking77): split sizes, intents, licence
- [Banking77 paper](https://arxiv.org/abs/2003.04807)
