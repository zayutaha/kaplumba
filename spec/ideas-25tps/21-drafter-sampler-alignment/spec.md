# 21 drafter-sampler-alignment — make the drafter guess under the same rules the chat samples with
## Goal
Exact acceptance keeps a draft with probability min(1, p/q). The chat's p is post presence-penalty(1.5), temp 0.7,
top_k 20, top_p 0.8; a draft outside that truncated support has p=0 and is always rejected, and penalized repeats
are mostly rejected (whatswrong research: 51.7% of positions had the drafter's top-1 already emitted). Apply the same
transforms to the drafter's distribution before choosing candidates — no training. Also evaluate dynamic block
length and bonus-token seeding. Target: tau 2.68 → 3.0+ offline (≥+10%), then an engine change.
## Restrictions
Offline only here; no training; no model run; exactness preserved by construction (q is whatever we propose with).
## Requirements
R1 Acceptance per position and tau for aligned-q vs today, bootstrap SE. R2 Theta sweep for dynamic block.
R3 Bonus-seeding estimate. R4 Statement of what the engine already does (path:line) so the follow-up spec is not a repeat.
## Acceptance
report.md with numbers; recommendation GO (write engine spec) or KILL; committed.
