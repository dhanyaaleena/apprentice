# Arms A, B and C (full size, seed 0)

Stream accuracy (and the weekly exam, where it ran) per week; cost per 1,000 tickets from the recorded calls.

| Week | A (frozen) | B (fast loop) | C (both loops) |
|---|---|---|---|
| 1 | 82.5% (exam 86.3%), $0.221 | 82.5%, $0.221 | 82.5%, $0.221 |
| 2 | 85.6% (exam 86.3%), $0.219 | 85.6% (exam 86.3%), $0.219 | 87.6% (exam 89.2%), $0.248 |
| 3 | 82.1% (exam 86.3%), $0.219 | 87.3%, $0.277 | 88.5%, $0.269 |
| 4 | 82.7% (exam 86.3%), $0.218 | 87.9% (exam 89.5%), $0.281 | 88.3% (exam 90.1%), $0.278 |
| 5 | 84.2% (exam 86.3%), $0.219 | 85.3%, $0.296 | 86.9%, $0.279 |
| 6 | 81.5% (exam 86.3%), $0.219 | 87.7% (exam 90.9%), $0.289 | 84.2% (exam 87.6%), $0.090 |
| 7 | 81.1% (exam 86.3%), $0.219 | 90.2%, $0.276 | 89.4%, $0.091 |
| 8 | 84.4% (exam 86.3%), $0.220 | 91.0% (exam 92.7%), $0.276 | 90.4% (exam 90.4%), $0.090 |

Paired on the same stream tickets, weeks 3-8 (exact sign test on the tickets where the two arms disagree):

- B (fast loop) vs A (frozen): 88.2% vs 82.7% (562 vs 228 tickets, p = 2.4e-33)
- C (both loops) vs A (frozen): 87.9% vs 82.7% (582 vs 265 tickets, p = 4.3e-28)
- C (both loops) vs B (fast loop): 87.9% vs 88.2% (283 vs 300 tickets, p = 0.51)

Computed by `make compare` from the runs' traces and weekly_eval rows in runs/calls.db.

<!-- CI test: a harmless change (this PR must pass) -->
