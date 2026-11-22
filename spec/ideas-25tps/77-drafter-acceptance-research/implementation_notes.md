# Implementation notes — spec 77
- 2026-11-22 created; user asked for opencode hy4-flash to find higher drafter acceptance.
- 2026-11-22 scope amended: user wants 15 tok/s at LESS than 10.7 GB → R5 added; worker relaunched.
- 2026-11-22 scope amended again: user says focus on the perfect drafter → R6 primary; worker relaunched.
- Report: α = 1−TV(p,q); 0.95 is not reached by any existing artefact; recommended path: distributional distillation, gated by a free offline TV audit (→ spec 78). The ft4 held-out dump (44k) is GONE (scratch cleared); only ~/.kaplumba/data/draft-proofreader (6275 records, 3154 draft cycles) remains.
