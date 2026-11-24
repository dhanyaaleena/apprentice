# Fine-tuning study: learning curve

**Finding:** ModernBERT overtakes the baseline from about 8,000 training tickets; at 8,000 it leads by +1.0 points.

Upper-bound experiment, not an arm: both models train on nested random subsets of the 8,000 stream tickets with their true Banking77 labels (the simulated bank never has these), and are scored on the 2,003 dev tickets. The weekly eval tickets are not used.

ModernBERT: `answerdotai/ModernBERT-base`, 5 epochs, lr 5e-05, batch 32, on Kaggle's free Tesla T4. Baseline: frozen MiniLM embeddings + logistic regression, on a laptop CPU.

| Training tickets | Baseline | ModernBERT | Gap | ModernBERT GPU train |
|---|---|---|---|---|
| 500 | 75.4% | 33.6% | -41.8 | 15s |
| 1,000 | 83.0% | 70.4% | -12.6 | 26s |
| 2,000 | 87.9% | 83.0% | -4.8 | 52s |
| 4,000 | 89.9% | 89.8% | -0.1 | 107s |
| 8,000 | 91.3% | 92.4% | +1.0 | 217s |

Computed by `make study-pull` from the files in `runs/study-learning_curve/`; recorded in the `small_models` table (run `study-learning_curve`).
