# Day 18: fine-tuned encoder vs baseline

**Decision: DROP the fine-tuned encoder; keep the baseline.** Week 8: fine-tuned 90.2% vs baseline 91.4% (-1.2 points; the bar is +2). Mean gain over weeks 1-8: -5.3 points.

Rule (config/run.yaml `slow_loop.finetune.min_gain`): keep the encoder only if it beats the baseline by at least 2 points on the weekly eval sample with the latest training set, since it costs a GPU to train every week and is slower to run.

Training sets: `sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5`, reviewer + Haiku labels (confidence >= 0.90). Eval: the 1,000 weekly-eval tickets (never trained on). Model: `answerdotai/ModernBERT-base`, 5 epochs, lr 5e-05, batch 32, on Kaggle's free Tesla T4 (11 GPU-minutes for all weeks).

| Week | Train rows | Baseline | Fine-tuned | Gain | New intents (baseline / fine-tuned) | GPU train |
|---|---|---|---|---|---|---|
| 1 | 662 | 72.2% | 50.5% | -21.7 | 0.0% / 0.0% | 19s |
| 2 | 1,333 | 75.4% | 66.5% | -8.9 | 0.0% / 0.7% | 36s |
| 3 | 1,971 | 78.3% | 74.8% | -3.5 | 0.0% / 0.0% | 54s |
| 4 | 2,610 | 78.7% | 76.0% | -2.7 | 0.0% / 0.0% | 73s |
| 5 | 3,249 | 88.1% | 86.7% | -1.4 | 70.9% / 70.1% | 91s |
| 6 | 3,856 | 90.6% | 89.4% | -1.2 | 87.3% / 89.6% | 107s |
| 7 | 4,483 | 91.2% | 89.5% | -1.7 | 88.8% / 91.0% | 125s |
| 8 | 5,125 | 91.4% | 90.2% | -1.2 | 91.0% / 91.8% | 143s |

Numbers are computed by `make finetune-pull` from the logits files in `runs/sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5/small_models/finetune/` and recorded in the `small_models` table.
