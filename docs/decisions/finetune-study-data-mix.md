# Fine-tuning study: data_mix

**Finding:** Best at week 8: mpnet-both, 92.1% on dev vs the baseline's 89.3% (+2.8 points).

Real weekly training sets from `sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5` (reviewer + Haiku labels), scored on the 2,003 dev tickets; the eval tickets are not used. Recipe: epochs 3, min_steps 2500, max_epochs 15, label_smoothing 0.1, select_on calib. The epoch kept is the one that did best on each set's own held-out calibration rows.

| Model | Week 8 | Best epoch (week 8) | GPU train (week 8) | Unknown intents, ≥ 90% sure (week 8) |
|---|---|---|---|---|
| baseline (reference) | 89.3% | – | – | 0 |
| baseline-both (reference) | 90.0% | – | – | 0 |
| baseline-conf80 (reference) | 89.6% | – | – | 0 |
| baseline-rewrites (reference) | 89.9% | – | – | 0 |
| modernbert-day18 (reference) | 90.0% | – | – | 0 |
| mpnet-base-data | 91.4% | 13 of 15 | 328s | 0 |
| mpnet-conf80 | 91.2% | 12 of 12 | 358s | 0 |
| mpnet-rewrites | 91.7% | 5 of 8 | 339s | 0 |
| mpnet-both | 92.1% | 6 of 7 | 356s | 0 |
| bge-both | 92.0% | 4 of 7 | 326s | 0 |

Computed by `make study-pull STUDY=data_mix` from `runs/study-data_mix/`; recorded in the `small_models` table (run `study-data_mix`).
