# Ablation: reviewer labels only

Does the slow loop need the large model's labels? Same run, same weeks; the small model trained on reviewer + Haiku (>= 0.90) labels vs reviewer labels only. Weekly-eval accuracy; Haiku alone is 86.3%. The gate column is what the deploy gate (v2.1-sample-aware) would decide against Haiku alone.

| Week | Labels | Training rows | Small model | Router takes (dev) | Whole system | Gate vs Haiku |
|---|---|---|---|---|---|---|
| 1 | full | 662 | 72.2% | 76.6% | 84.5% | refuses |
| 1 | reviewer only | 254 | 39.8% | 23.0% | 83.1% | refuses |
| 2 | full | 1,333 | 75.4% | 89.6% | 81.7% | refuses |
| 2 | reviewer only | 490 | 45.9% | 37.0% | 82.2% | refuses |
| 3 | full | 1,971 | 78.3% | 92.8% | 82.7% | refuses |
| 3 | reviewer only | 738 | 55.0% | 52.6% | 80.9% | refuses |
| 4 | full | 2,610 | 78.7% | 94.3% | 82.9% | refuses |
| 4 | reviewer only | 984 | 57.7% | 58.6% | 81.4% | refuses |
| 5 | full | 3,249 | 88.1% | 100.0% | 88.1% | refuses |
| 5 | reviewer only | 1,225 | 61.3% | 67.5% | 80.2% | refuses |
| 6 | full | 3,856 | 90.6% | 100.0% | 90.6% | accepts |
| 6 | reviewer only | 1,467 | 63.4% | 73.2% | 80.7% | refuses |
| 7 | full | 4,483 | 91.2% | 100.0% | 91.2% | accepts |
| 7 | reviewer only | 1,703 | 64.5% | 78.3% | 79.4% | refuses |
| 8 | full | 5,125 | 91.4% | 100.0% | 91.4% | accepts |
| 8 | reviewer only | 1,950 | 67.6% | 81.7% | 80.0% | refuses |

Computed by `make ablation-labels` from the saved small models, the dev tickets Haiku answered and Haiku's weekly-eval answers.
