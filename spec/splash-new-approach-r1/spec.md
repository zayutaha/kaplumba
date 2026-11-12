# splash-new-approach-r1 — research spec
## Goal
Find ONE completely different approach to raise Splash sampled tg/s toward 25 (today: stack default 13.4–13.6 on a noisy box, 15.96 on a quiet one; all-off 12.35–14.27). Must not be another lookahead/prefetch/predictor variant, reader-count, defrag, kernel-tile, or anything in ~/.kaplumba/scratch/research/agy/tried-ledger.md.
## Facts to build on
- Step ≈ 123 ms: GPU+CPU 57 ms, SSD wait 66 ms; demand 109 MB/token, speculative 149 MB/token (54% wasted); disk ceiling 4.4 GB/s on packed file; tau ~1.75 tokens/cycle.
- Deep lookahead depth>1 slower (ledger 2026-11-12). Perfect-foresight ceiling ~20.
## Restrictions
Exact output (greedy identical / distribution-exact), no KV quantization, memory not higher, single user, no drafter fine-tune, no lossy experts. Research only: no product code; at most one short model run (via engine lock, ≤5 min) to validate the key assumption.
## Deliverable
evidence/proposal.md: (1) the approach in plain words with ASCII diagram; (2) why it is not in the ledger; (3) a number-backed estimate of tok/s gain from existing logs/counters; (4) one cheap test that would kill it, and its result if run; (5) implementation sketch (files, flags) good enough for me to write an implementation spec. Also list 2 runner-up ideas in one line each.
