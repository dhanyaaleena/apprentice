# Fine-tuning: final model

**Decision: DROP: keep the baseline as the slow loop's small model.** Week 8 on the 1,000 eval tickets: fine-tuned 92.1% (± 0.3 over 3 seeds) vs baseline 91.4% (+0.7 points; the bar is +2).

Setup chosen on the dev tickets in runs 1-2: `sentence-transformers/all-mpnet-base-v2` (mean pooling, lr 5e-05), epochs 3, min_steps 2500, max_epochs 15, label_smoothing 0.1, select_on calib; data mix `both` (reviewer labels + Haiku labels down to 0.80 + Haiku rewordings of reviewer-labelled messages reviewed by that week). Scored here once on the weekly eval tickets, which no step of the study used.

| Week | Training rows | Baseline | Fine-tuned | Gain | New intents (baseline / fine-tuned) | Unknown intents, ≥ 90% sure | GPU train |
|---|---|---|---|---|---|---|---|
| 1 | 1,662 | 72.2% | 71.8% | -0.4 | 0.0% / 0.0% | 0 of 110 | 92s |
| 2 | 3,285 | 75.4% | 78.5% | +3.1 | 0.0% / 0.0% | 0 of 96 | 178s |
| 3 | 4,938 | 78.3% | 78.7% | +0.4 | 0.0% / 0.0% | 0 of 96 | 267s |
| 4 | 6,562 | 78.7% | 80.2% | +1.5 | 0.0% / 2.2% | 0 of 64 | 305s |
| 5 | 8,183 | 88.1% | 90.9% | +2.8 | 70.9% / 85.8% | 0 of 0 | 290s |
| 6 | 9,785 | 90.6% | 91.9% | +1.3 | 87.3% / 88.8% | 0 of 0 | 313s |
| 7 | 11,350 | 91.2% | 91.6% | +0.4 | 88.8% / 88.8% | 0 of 0 | 324s |
| 8 | 13,007 | 91.4% | 92.4% | +1.0 | 91.0% / 90.3% | 0 of 0 | 327s |

Week 8 seeds: seed 0 92.4%, seed 1 91.9%, seed 2 91.9%

Logits for every stream, eval and dev ticket are kept in `runs/sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5/small_models/mpnet/` for routing; recorded in the `small_models` table.
