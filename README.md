# Learning support agent

A customer-support agent for a fictional bank (Larkspur) that **learns from reviewer corrections while
it runs**. A fast loop turns corrections into memory within the week; a slow loop trains a small model
that takes over the tickets it is sure about. Every update has to pass a gate before it goes live.

**See it:** the [live dashboard](https://larkspur-apprentice.netlify.app) (read-only, with an in-browser
"try the small model" box) and a [4-minute narrated demo video](https://github.com/dhanyaaleena/apprentice/releases/tag/demo-v1)
(`make demo-video` re-records it; see [scripts/demo](scripts/demo/README.md)).

Replaying the same 8 simulated weeks (8,000 Banking77 tickets) three ways:

| Arm | Weeks 3–8 accuracy | 95% CI | Cost per 1,000 tickets, weeks 6–8 |
|---|---|---|---|
| A: frozen (Claude Haiku, no learning) | 82.7% | [81.7, 83.7] | $0.219 |
| B: fast loop (memory of corrections) | **88.2%** | [87.4, 89.0] | $0.280 |
| C: both loops (memory + a small model) | **87.9%** | [87.1, 88.7] | **$0.090** |
| C, fixed router (rerun, one seed) | **89.5%** | – | $0.128 |

**The fast loop makes the agent more accurate (+5.6 points over frozen, CI [+4.7, +6.5]). The slow loop
then makes it cheap: arm C matches arm B (−0.3 points, CI [−1.1, +0.5]) at a third of the cost once its
small model goes live.** The first arm C paid for that: its router took every ticket, and on the fixed
weekly exam it scored 2.3 points below arm B in week 8 (CI [−4.2, −0.6]). With the router's threshold set
against Haiku *with* memory, the rerun beats B on the stream (+1.3, [+0.5, +2.0]) and ties on the exam
(+0.2, [−1.2, +1.7]) at $0.128 per 1,000 tickets ([router fix](docs/results/router-reference.md)). A
ticket the small model takes skips Haiku's classification call; Haiku still writes its short reply.

![Stream accuracy by week](docs/results/charts/arms-accuracy.svg)
![Cost per 1,000 tickets by week](docs/results/charts/arms-cost.svg)

Every number here is in [`docs/results/summary.json`](docs/results/summary.json), produced by
`make analysis` from the runs' traces (bootstrap CIs, 2,000 resamples, paired on the same tickets).
The plan this was built from is [PLAN.md](PLAN.md).

## How it works

```
ticket ──► router ──► small model sure? ──yes──► small model's intent ──┐
               │                                                          ├─► cheap reply from the
               └────────────── no ──► Claude Haiku + memory ─────────────┘   policy section + action
                                      (5 similar past corrections,
                                       rules for repeated mix-ups)

reviewer (up to 300/week: the least-sure tickets + a random 20%)
   ├─► fast loop: corrections → new memory version → regression + canary gate → live (or logged rejection)
   └─► slow loop: weekly training set (reviewer labels + Haiku's ≥0.90 answers) → small model →
                  router (threshold chosen on dev) → deploy gate (whole system on the weekly eval) → live
```

- **Everything is traced.** Each model call, ticket trace, review label, gate decision, memory version,
  training set and model card is stored in `runs/calls.db` or written once under `runs/<run>/`, and
  shown in the dashboard (`make ui`, http://localhost:8765). Versions are never edited in place; a live
  version is a pointer file, and rollback moves the pointer.
- **Data:** [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (CC BY 4.0), replayed as 8
  weeks of 1,000 tickets. Ten intents are held back until week 5; policy v2 changes 13 values in week 6.
- **Models:** Claude Haiku 5.5 is the agent and cheap replier (chosen on Day 6: 81.5% on the canary at
  $0.13 per 1,000, vs Sonnet's 84.0% at $2.25). The small model is frozen MiniLM sentence embeddings +
  logistic regression, retrained on the laptop in about a second.

## Three tickets

**A fix that worked.** Week 2, ticket `train-06014`: *"Why is it taking so long for my pending
transaction to post as cleared?"* The frozen agent answered `pending_card_payment`; the true intent is
`pending_transfer`. In arm C, memory v2 put a reviewer correction into the prompt (similarity 0.66):
*"I have a pending transaction" → `pending_transfer` (not `pending_card_payment`)*, and Haiku answered
`pending_transfer`. Of the 317 tickets arm C got right through Haiku that the frozen agent got wrong,
218 had a retrieved correction of exactly that mistake.

**A rejected update.** Week 1, arm C: memory v1 (corrections + new rules) raised canary accuracy but kept
only 96.3% of 54 past right answers (the gate needs 98%), so it was refused and v0 stayed live. It had
broken, for example, *"I paid with a card and there is an extra charge. Why?"* (`card_payment_fee_charged`
→ it said `extra_charge_on_statement`). The retry without the new rules passed. Rejections, reasons and
broken tickets are in `runs/<run>/memory/gate_log.jsonl` and the Memory tab.

**A confidently wrong small-model call.** Week 6, ticket `train-01010`: *"Can I get my card fast
tracked?"* The small model live that week (trained to week 5) answered `card_arrival` with 98.8%
confidence; the true intent, `card_delivery_estimate`, is one of the ten new intents it had seen only
briefly. In week 6 it took 257 of the 258 new-intent tickets and got 79 wrong (31%), falling to 13% by
week 8. Confidence alone does not catch intents a model has barely seen.

![Arm C routing](docs/results/charts/routing-share.svg)

## Findings

1. **Memory of corrections is the big win.** Five similar past corrections in the prompt took Haiku from
   81.5% to 90.5% on the dev canary (Day 12) for +$0.03 per 1,000. One-line rules written from repeated
   mix-ups made things slightly worse (85.5% vs 87.0%): they encoded some of Banking77's noisy labels.
   The regression gate catches exactly that.
2. **A small model can replace the big one where it is sure, if the router's bar is set right.** The
   first arm C set its confidence threshold against Haiku *without* memory (86%). The small model cleared
   that by week 6, the threshold fell to 0.16, and it answered every ticket: $0.09 per 1,000 against arm
   B's $0.28, but 2.3 points behind on the week-8 exam. Measured against Haiku *with* the next week's
   memory on a fixed 600-ticket dev sample, the router hands its unsure ~20% back: arm C then beats B on
   the stream (+1.3 points [+0.5, +2.0], weeks 3–8), ties on the exam (+0.2 [−1.2, +1.7]) and costs
   $0.13 per 1,000. The check itself is ~600 Haiku calls a week (~$0.10), a fixed cost outside the
   per-ticket figure ([router fix](docs/results/router-reference.md); one seed).
3. **It needs the big model's labels.** Trained on reviewer labels only, the small model never gets good
   enough to pass the deploy gate (whole system ~80% vs Haiku's 86.3%; [ablation](docs/results/ablation-labels.md)).
   Haiku's confident labels are ~98% right and give it 2.6× more data.
4. **Safety gates need enough tickets to judge.** At 250 tickets a week the fast loop's "keep 98% of past
   right answers" check has 15–112 random tickets, so one or two broken tickets reject an update; the
   loops barely learn and the arms tie ([seeds](docs/results/seeds.md)). At 1,000 a week they work.

## Fine-tuning study

The slow loop's small model was meant to be a fine-tuned encoder. A study on Kaggle's free GPU asked
when that pays off ([decisions](docs/decisions/)):

| Step | Result (week 8) |
|---|---|
| ModernBERT-base, default recipe (Day 18) | 90.2% vs the baseline's 91.4% on eval: **dropped** |
| Learning curve, true labels, 500 → 8,000 tickets | ModernBERT trails by 41.8 points at 500, overtakes only at ~8,000 (+1.0) |
| Run 1: sentence-trained encoders + a better recipe | all-mpnet-base-v2 91.5% vs 89.3% on dev (net +44 tickets, p = 0.0001) |
| Run 2: + Haiku rewordings of reviewed messages ($0.15) | 92.1% on dev (+0.7 over run 1, not significant) |
| Run 3: final, all weeks, 3 seeds, eval once | 92.1% ± 0.3 vs 91.4%: +1.0, CI [−0.3, +2.3]; **dropped** (bar: +2) |

Fine-tuning wins in the middle weeks and right after the new intents arrive (week 5, new intents:
85.8% vs 70.9%), but by week 8 the frozen-embedding baseline catches up, so it is not worth a GPU every
week. Dev overstated the gain (+2.8 on dev, +0.7 on eval): the best of ten setups chosen on dev.

![Learning curve](docs/results/charts/finetune-learning-curve.svg)
![Small models by week](docs/results/charts/finetune-weekly.svg)

## Rules changed along the way (disclosed)

- **Router threshold slice.** The plan picks the threshold on held-out reviewer labels, but the reviewer
  only sees Haiku's least-sure tickets (Haiku ~55% right there), so "match Haiku" routed everything. The
  threshold is chosen on dev tickets Haiku answered instead.
- **Deploy gate v2.1.** The plan's per-intent rule ("no intent drops > 10 points") refused even two
  copies of the same model at this eval size: comparing Haiku with itself on random 13-ticket halves
  flagged ~9 intents. A drop now counts only if a sign test on the tickets the two systems disagree on is
  clear (p < 0.05), and cost differences under $0.001 per 1,000 are ignored. The v1 decisions stay in
  the log.
- **Weekly exam bug.** Until it was found, the exam used the bare classifier (no memory, no router), so
  it read 86.3% for every arm. Fixed; arm C's exam was rebuilt from its logs.
- **Router reference (after the main runs).** Arm C's threshold was first measured against Haiku
  without memory; the rerun measures it against Haiku with memory (`slow_loop.router.reference` in
  `config/run.yaml`). The first run stays in the results for comparison
  ([decision](docs/decisions/router-reference.md)).
- **Cost settings.** One fast-loop candidate per week and the exam in weeks 2/4/6/8; seeds 1–2 ran at
  250 tickets a week.

## Run it

Needs macOS or Linux, Python 3.11+, [uv](https://docs.astral.sh/uv/), and an Anthropic API key.

```bash
git clone https://github.com/dhanyaaleena/apprentice && cd apprentice
cp .env.example .env            # put your ANTHROPIC_API_KEY in .env (gitignored)
make setup                      # uv sync
make data                       # download Banking77 (checksum-pinned)
make test                       # unit tests, no API calls
make smoke                      # one real API call, then the same call from the cache
```

**Rerun an arm.** Each run is capped by a per-run budget (`config/run.yaml`, or `BUDGET=…`), traced
ticket by ticket, and resumable: re-running skips tickets already traced.

```bash
make simulate ARM=frozen PER_WEEK=100 NO_EXAM=1   # arm A, 8 weeks x 100 tickets, about $0.20
make simulate ARM=fast PER_WEEK=100 NO_EXAM=1     # arm B, about $0.50
make simulate ARM=fast BUDGET=3                   # arm B at full size with the weekly exam, about $2.50
make ui                                           # watch it in the dashboard
```

Arm C (`ARM=both`) also needs the reference runs its router and deploy gate read: the full frozen run
(`make simulate ARM=frozen`), Haiku on the eval sample (`make eval ARM=frozen`) and on dev
(`make dev-haiku`), about $2.50 in all. Then `make compare` and `make analysis` rebuild the comparison,
the CIs and the charts from the traces.

The fine-tuning study runs on Kaggle (`make study-push STUDY=…`, `make study-pull STUDY=…`; needs a
Kaggle API token). CI (`.github/workflows/ci.yml`) runs lint and the unit tests on every pull request,
then a 50-ticket canary check (≥ 70%) when the `ANTHROPIC_API_KEY` secret is set.

## Cost

The whole project, every experiment included, cost **$19.50** in API calls (recorded per call in
`runs/calls.db`, Costs tab); fine-tuning used Kaggle's free GPU, and the small model trains on a laptop.
