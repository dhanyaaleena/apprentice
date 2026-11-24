# Fine-tuning study: backbones

**Finding:** Best at week 8: mpnet-base, 91.5% on dev vs the baseline's 89.3% (+2.2 points).

Real weekly training sets from `sim-frozen-s0-full-classify-v1-reply-v1-claude-haiku-5-5` (reviewer + Haiku labels), scored on the 2,003 dev tickets; the eval tickets are not used. Recipe: epochs 3, min_steps 1000, max_epochs 30, label_smoothing 0.1, select_on calib. The epoch kept is the one that did best on each set's own held-out calibration rows.

| Model | Week 2 | Week 8 | Best epoch (week 8) | GPU train (week 8) | Unknown intents, ≥ 90% sure (week 2) |
|---|---|---|---|---|---|
| baseline (reference) | 76.7% | 89.3% | – | – | 0 |
| modernbert-day18 (reference) | 68.7% | 90.0% | – | – | 13 |
| modernbert | 76.8% | 90.0% | 4 of 7 | 219s | 5 |
| bge-base | 77.7% | 91.0% | 6 of 7 | 140s | 28 |
| mpnet-base | 77.1% | 91.5% | 7 of 7 | 153s | 0 |
| bge-base-no-smoothing | – | 90.9% | 6 of 7 | 138s | – |

Computed by `make study-pull STUDY=backbones` from `runs/study-backbones/`; recorded in the `small_models` table (run `study-backbones`).
