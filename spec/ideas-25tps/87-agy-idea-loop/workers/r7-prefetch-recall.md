Read WORKER-RULES.md first, then /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/implementation_notes.md
(especially the sections dated 2026-11-24 at the end). Rules: no new hardware, exact output, no footprint increase,
no drafter retraining, no Python in engine code. Ideas + code reading only: no edits, no builds, no model runs.

Round 7 — one question, answered from the CODE: how do we make the next-layer expert prefetch cover far more of the
decode misses, now that the SSD has spare time (77% busy, 46 ms idle per 199 ms cycle)?

Measured facts (coordinator trace, read-ahead limit 4): per decode block, ~2.05 ms waiting for the block's own reads,
then ~1.28 ms GPU-only tail (block L experts + L+1 mixers + router) during which the SSD only has prefetch work.
Decode lookups: arena hit 52%, miss-predicted 15%, miss-UNPREDICTED 33%. Raising SPLASH_EXPERT_PREFETCH_LIMIT and
READ_AHEAD bounded:N from 4 to 8–12 gave +7% (16 slipped). Prediction affects only WHEN bytes load, never values, so
any predictor is exact.

Read runtime/model/ExpertStore.cpp (appendLookahead ~2404, the early.want path ~2157, planAhead/startAheadLocked,
lookahead rings, slot admission/eviction of prefetched experts), runtime/model/ExpertLookahead.hpp, and the
lookahead GPU dispatches (search SPLASH_LOOKAHEAD_PARTIAL / lookaheadSets). Then answer in out/r7/ideas.md:
1. Exactly what limits recall today: the per-block cap (max 16), the provisional chain's accuracy (resident-only
   output), timing (prediction ready too late), slot admission (prefetch evicting useful experts), reader priority?
   Cite file:line for each.
2. Why limit 16 can be slower than 12 (pollution? reader contention with demand? GPU cost?), from the code.
3. Up to 5 concrete changes ranked by expected gain, each with: mechanism, files/lines, why exact, expected effect on
   the 33% unpredicted share and on tok/s (arithmetic on 199 ms cycle, 153 ms SSD busy), risk, cheapest test
   (preferably an env-flag sweep that already exists, e.g. SPLASH_LOOKAHEAD_CHAIN=full, LOOKAHEAD_ROWS,
   DEEP_LIMIT, DEEP_INFLIGHT; say which flags exist today and which need code).
Consider in particular: prefetching low-confidence candidates into the OS page cache only (F_RDADVISE / cached
pread into a scratch buffer, no arena slot) so wrong guesses cannot evict arena experts; merging the previous
token's same-layer routes; per-row vs union ranking. Stop when out/r7/ideas.md is written; 5-line summary.
