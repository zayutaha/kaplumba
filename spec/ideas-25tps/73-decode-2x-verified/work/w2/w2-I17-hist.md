verdict: KILL

killing fact (if KILL): Byte-marginal / cache-cost pricing of verify rows is a re-run of the already-killed "cost-min width" tradeoff — D13 "abort rows mid-forward by actual miss cost" = 1.55% ms/token gain, BELOW the 3% keep bar (`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:121-126`; corroborated D28 `:257-263`). The proposed "admit/order rows cheapest-first under a union-byte cap" and "skip resident experts" are ALREADY SHIPPED in the candidate-admission path (`ExpertCandidateSelector.cpp:53-66`: rankedUnion sorted, resident/inFlight skipped, `ExpertAdmissionBudget` experts/slots/bytes caps), and the verify-row cost is already learned from measured wall time that INCLUDES the store's miss reads (`VerifyBudget.hpp:18-24`, allocator objective `sampling.metal:1594-1604`). Only the cost signal's granularity is new, and its offline input does not exist (note 4).

recomputed gain (physics angle): N/A — history killer. Decisive derived check carried in the sources: +1 priced row at ~50% miss ≈ 577 MB/cycle vs only ~58 MB/cycle available for +5% τ (`work/w1/w1-L11-inte.md:43-45`); a priced row pays only at ≥95% residency and the trace shows only row1 clears it (86.5%, still short). I17's own "realistic +1–5%" sits entirely inside the killed <3% band, and its best case (15.3 tok/s) is ~9 tok/s short of 24.4.

what would prove it offline (if SURVIVES/UNSURE): N/A — KILL.

notes:
1. D14 overlap-biased q̃ KILL: ≤8.8% of draft misses addressable, ≤6.5% bytes, ~2% realistic <+3% bar (`SIXTY_LOG.md:128-133`) = GF3-03/GB1-01 "reweight q toward resident candidates".
2. D15 sibling byte-budget KILL: union 21.8→45.5 distinct experts (2.09×), ~6 new experts/added row, +0.5–0.6 GB/cycle at W=8, negative tg/s (`SIXTY_LOG.md:135-141`) = GE-01 union-shrink; `w1-L30-inte.md:31-33` measures only 29.9% (6.16/20.63) cross-row overlap, so a wrong row choice GROWS the union.
3. D29 per-layer miss/slot table KILL: static non-uniform 48-layer slot table already shipped, per-block 48.2% < shared 53.0%, no miss-per-layer skew (`SIXTY_LOG.md:265-270`; `w1-L44-inte.md:11`) = the "per-layer 48-entry marginal_bytes table".
4. Offline proof BLOCKED: no candidate→expert map exists. `routes.jsonl` `selected`/`inverse` cover only the actual chain-token verify rows (row0 always admitted), never the 16 candidates/position needed to price a row (`w1-L44-inte.md:19-20`); GF3-03 itself is marked BLOCKED in `work/w1c/IDEAS.md:25`.
5. Fixed 8-row verify tile confirmed in the trace (`tile_rows=8`, `expert_tile=8`), with `verify_rows` a single scalar count — repricing rows cannot change the fixed GPU dispatch; staged-lane/scalar-cost invariants hold (`w1-L11-inte.md:3-12`).
6. Exactness survives (stopping time on draft confidence + pre-check cache state; `sampling.metal:1649-1672`) and memory delta ≈0. The kill is purely prior-art + data-blocked offline proof; both W1b parents (GB1-01/GF3-03) already flag low confidence and "no standalone win".
