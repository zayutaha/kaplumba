# 10 demand-priority-reads — never let a guess block a must-have read
## Goal
Demand reads (the step cannot continue without them) share one queue with speculative and lookahead reads
(nice-to-have). The overlap audit flagged head-of-line blocking as unproven. If a must-have read waits behind
guesses, every ms of that is pure stall. Measure; if real, give demand reads priority and cancel stale guesses.
## Restrictions
Exact; no memory increase; no reader-count change (dead); flag-gated.
## Requirements
R1 Latency histogram of demand reads with speculation on/off. R2 Priority bypass + cancellation. R3 ABAB x3.
## Acceptance
Demand p50 latency −20% and tg/s ≥+4%, or written kill with the histogram.
