# Implementation notes (48)

## T0 inventory (2026-11-15) — evidence/t0 (production env), evidence/t0b (--max-cache-disk 0)
Worktree ~/.kaplumba/dev/wt-harvest, branch agent/harvest from agent/ttft eb38354; build `make -j6 build/splash`. Uncommitted-in-spec engine diagnostic: SPLASH_LOG_ALLOCS=<MB> in MetalBackend.mm newBuffer logs `[alloc] MB storage label` to stderr (server.log).
Harness bench/r95.py (copy of spec 46; PORT 19021, BIN wt-harvest; env R95_ARGS adds server args). NOTE: `pgrep -f r95.py` inside a shell matches the shell itself; use `pgrep -f '[r]95.py'`.
Live allocs >=8 MB, production env (steady = resident during decode):
- experts/arena-0..47: 8359 MiB (the slots). experts/staging 210 MB, constant, 80 places (stagingCycleRows=1 lane*8 rows*10). ExpertStore.cpp:502 stagingOf; roundPlaces :933: a decode load with routable<=places runs in ONE round, else half the places per round. Verdict NEEDED: shrinking makes cycles of >4 verify rows take 2 SSD rounds (decode slowdown). Not idle.
- target/head.bin 509, target/layer-* weights, draft/model.bin 260.5 (draft weights; codebook int8 forbidden), kv-extent-0 103.5 (KV for 16K ctx), qwen-shared-decode 65.6, qwen4-decode-scratch 15: needed.
- qwen-state-lane-0-gdn-0/-gdn-1 110.4 each: current + parity (double-buffered recurrent state; verify writes the other parity so a rejected draft rolls back). Needed for speculative verify. qwen-state-lane-0-draft 40: needed.
- qwen-state-cache-gdn-0 110.4: the in-memory cached snapshot cell; still allocated with the disk tier off. Single cell, backs prefix snapshot reuse; not removed.
- qwen-state-staging 113.2 (QwenState.cpp:267): only exists when the SSD cache tier is on. REMOVED by --max-cache-disk 0 (no code). Cost: disk tier off = no SSD prefix/state cache across lane eviction (KEEP_LANE in-memory resume unaffected; 16K ctx KV is in memory anyway). t0b: steady footprint 14,356,516,920 -> 14,222,987,368 (-133.5 MB) peak 15,259,865,144 -> 14,856,294,648 (-403 MB; single run, peak noisy).  Candidate #1, needs user OK since it drops a feature.
- Prefill: qwen-shared-prefill 389.7 + qwen4-prefill-scratch 101.9 = 491.6 MB, allocated at each request's prefill, freed after (alloc log repeats per request; 4 at startup = plan/probe). PEAK only, not steady. Sized for 128-row alignment although spec-42 prefill uses 5 rows/command (prefillScratchRows rounds to 128, RuntimeArenas.hpp:122). Shrinking would lower PEAK but not steady, so by the spec's own steady+peak rule it cannot fund slots (slots are permanent).
- load/rows, target/draft layer buffers: load-time transients, freed.
Summary: no item is truly idle except the state-staging 113 MB (only by dropping the SSD cache tier). 

## T5 round 1 (evidence/t5, t5.log, bench/agg.py): optimal vs coordinator byte-aware table (floor 40)
Engine rejects slot count < 40 ("SPLASH_EXPERT_SLOTS_BY_LAYER slot count for layer 31 is out of range (38, min 40, max 512)"; evidence/t5-aborted). Table used = evidence/table40.txt (layer31 38->40, layer0 148->146; sum 4240). Production env, 4 turns x 384 tok sampled, fresh server per rep, ABAB x3. NOTE the r95 `tgs` field is 0 on this build (decode_wall_ms metric absent); tg/s here = per-turn "t65" (tokens after 64, from stream timing).
 opt: kept 74.88% [73.94-75.11] ready 81.74% [80.96-81.86] t65 tg/s 15.70 [15.43-15.71] TTFT t1 4.05 t4 5.10 s  fp steady 14.36 GB peak 15.26 GB; arena 8359 MiB 4187 slots
 tbl40: kept 75.10% [74.93-76.31] ready 82.03% [81.91-82.98] t65 15.83 [15.59-16.02] TTFT t1 4.88 t4 6.27 s  fp steady 14.34 GB peak 15.22 GB; arena 8339 MiB 4240 slots
 => kept +0.2 pt median (+1.2 in rep1, noisy), ready +0.3 pt, tg/s +0.8% (inside spread), TTFT +20..23% (prefill rows 5 -> 3). Footprint not higher. Not a win as is.
Fix: floor 58 (keeps 5 prefill rows). knap2.rb = knap.rb with FLOOR and EXTRA(bytes) env: floor 58 same budget -> 4238 slots (-2 vs floor-40 sim), table evidence/tableB58.txt; floor 58 + 118,751,232 B (state-staging, freed by --max-cache-disk 0) -> 4296 slots, evidence/tableC58.txt. 
Disk-tier-off evidence (t0b): --max-cache-disk 0 drops qwen-state-staging 113.2 MB, steady footprint -133.5 MB (single run).
