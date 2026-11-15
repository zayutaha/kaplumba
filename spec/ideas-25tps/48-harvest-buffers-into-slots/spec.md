# 48 — Move idle non-cache memory into expert cache slots (net footprint not higher)

## Goal
User target: kept (resident) hit toward 89%. At fixed bytes, more slots is the surest lever: cap4 sim, production LRFU,
87 -> 93 slots/layer gives 80.1% -> 81.8% kept (agy r45/m1 table, held-out). Find memory the engine holds but does not
need in single-user chat, shrink it, and give exactly those bytes to the expert arena.
Target metrics: kept-hit (live /status counters), multi-turn sampled tg/s, footprint bytes.

## Non-goals / restrictions
- Footprint (`footprint -p PID -f bytes`, steady and peak, prefill and decode) must not rise vs deployed.
- NO quantization or precision change of anything (user directive: no "quantization tricks"). Drafter codebook int8 is OUT.
- No KV quantization; no quality loss (greedy token-identical); no new hardware.
- Must not break spec 42 (SPLASH_PREFILL_SLOT_MARGIN=8, prefill 5 rows/command) or multi-turn KEEP_LANE.

## Requirements
R0 Live inventory (production launcher env): every Metal allocation >10 MB with name, size, and when it is used
   (prefill/decode/idle/rollback). Use the engine's memory audit / allocation names (status memory_plan, server log,
   splash-memory-trim-r9 notes). Candidates from agy r46/c (UNVERIFIED): expert staging 220 MB sized for 80 places;
   qwen-state-staging 119 MB (SlotFile snapshots); GDN recurrent double buffer gdn-1 116 MB; plus any other.
   For each: is it needed in single-user chat? (e.g. the GDN double buffer may be required for draft rollback;
   staging places may be needed by 5-row prefill.) Write the verdict per item with code refs.
R1 For each item that is truly idle/oversized: shrink it behind a flag, add the freed bytes to expert slots
   (SPLASH_EXPERT_SLOTS_BY_LAYER table scaled, or a new SPLASH_EXPERT_EXTRA_SLOTS=N distributed per the optimal table),
   so total footprint is unchanged or lower.
R2 Tests: unit tests for sizing; greedy identity flag on/off on 4-turn chat; sabotage (shrink below the true need and show
   a test or run fails loudly, not silently).
R3 Live ABAB multi-turn (spec 43 bench/mt.py or spec 46 bench/r95.py), >=3 interleaved pairs, fresh server each:
   kept%, ready%, tg/s median+range, footprint bytes peak+steady.
## Acceptance
Keep (default-on + deploy with backup) if footprint not higher, identity PASS, kept-hit up by >=1 pt, tg/s not lower
(median, non-overlapping not required for tg/s if kept and bytes/token improve). Otherwise KILL with numbers.
## Open questions
None.
