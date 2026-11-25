# Arms A, B and C (n100 size, seed 0)

Stream accuracy (and the weekly exam, where it ran) per week; cost per 1,000 tickets from the recorded calls.

| Week | A (frozen) | B (fast loop) | C (both loops) |
|---|---|---|---|
| 1 | 78.0% (exam 86.3%), $0.231 | 78.0%, $0.231 | 78.0%, $0.231 |
| 2 | 84.0% (exam 86.3%), $0.217 | 84.0%, $0.217 | 84.0%, $0.217 |
| 3 | 84.0% (exam 86.3%), $0.218 | 83.0%, $0.247 | 84.0%, $0.218 |
| 4 | 80.0% (exam 86.3%), $0.219 | 81.0%, $0.247 | 82.0%, $0.245 |
| 5 | 82.0% (exam 86.3%), $0.221 | 84.0%, $0.246 | 84.0%, $0.243 |
| 6 | 86.0% (exam 86.3%), $0.214 | 85.0%, $0.243 | 82.0%, $0.240 |
| 7 | 81.0% (exam 86.3%), $0.217 | 87.0%, $0.243 | 84.0%, $0.244 |
| 8 | 81.0% (exam 86.3%), $0.219 | 86.0%, $0.249 | 84.0%, $0.248 |

Paired on the same stream tickets, weeks 3-8 (exact sign test on the tickets where the two arms disagree):

- B (fast loop) vs A (frozen): 84.3% vs 82.3% (31 vs 19 tickets, p = 0.12)
- C (both loops) vs A (frozen): 83.3% vs 82.3% (24 vs 18 tickets, p = 0.44)
- C (both loops) vs B (fast loop): 83.3% vs 84.3% (18 vs 24 tickets, p = 0.44)

Computed by `make compare` from the runs' traces and weekly_eval rows in runs/calls.db.
