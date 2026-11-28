# Router reference: Haiku with memory, not frozen Haiku

**Decision.** Arm C's router picks its confidence threshold so that routed accuracy stays within 0.5
points of *Haiku with the memory that goes live next week*, measured on a fixed, deterministic sample of
600 dev tickets. Before, the reference was Haiku's recorded dev answers *without* memory.

**Why.** The plan says "routed accuracy within 0.5 points of the large model's". In arm C the large
model the small one replaces is Haiku *with* the fast loop's memory, not frozen Haiku. Against frozen
Haiku (86%) the small model cleared the bar by week 6; the threshold fell to 0.16 and it answered every
ticket, including the ones it was unsure about. On the week-8 exam that cost 2.3 points against arm B
(90.4% vs 92.7%). Replaying that exam with higher thresholds showed the router's confidence does
separate its weak tickets: handing back ~10% brought it level with B.

**Result** (`make router-reference`, one seed): arm C beats B on the stream, weeks 3-8, by +1.3 points
[+0.5, +2.0]; ties on the week-8 exam, +0.2 [-1.2, +1.7]; serving cost $0.128 per 1,000 tickets in weeks
6-8, against B's $0.280 and the first C's $0.090.

**Cost of the check.** 600 Haiku calls a week (4,800 over the run, ~$0.10 a week at list price),
outside the per-ticket cost like the memory gate's calls. It doesn't grow with traffic, and weeks where
the memory didn't change are served from the cache. At 1,000 tickets a week it takes most of the
$0.15 weekly serving saving against B; at 10,000 a week it is a small fraction.

**Not changed.** The deploy gate still scores candidates with Haiku's recorded eval answers without
memory for the tickets they hand back; both sides of each comparison are scored the same way.
The first arm C run stays in the results for comparison (`...-ref-memory` is the rerun).
