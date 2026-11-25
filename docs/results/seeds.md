# Arms across seeds

Seed 0 is the full-size run (1,000 tickets a week); seeds 1-2 use 250 a week to save cost. A seed changes which tickets the reviewer samples at random, so the learning arms learn from different labels. Differences are paired on the same stream tickets, weeks 3-8 (exact sign test).

| Seed | Size | A | B | C | B - A | C - A | C - B | $/1k weeks 6-8 (A / B / C) |
|---|---|---|---|---|---|---|---|---|
| 0 | full | 82.7% | 88.2% | 87.9% | +5.6 (p 2.4e-33) | +5.3 (p 4.3e-28) | -0.3 (p 0.51) | $0.219 / $0.280 / $0.090 |
| 1 | n250 | 82.3% | 82.3% | 84.8% | +0.1 (p 1) | +2.5 (p 0.0019) | +2.5 (p 0.0016) | $0.219 / $0.245 / $0.258 |
| 2 | n250 | 82.3% | 82.5% | 83.1% | +0.3 (p 0.76) | +0.9 (p 0.2) | +0.6 (p 0.38) | $0.219 / $0.260 / $0.254 |

Computed by `make compare SEEDS=...` from the runs' traces.
