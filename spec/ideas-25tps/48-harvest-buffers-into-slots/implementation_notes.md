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

## Guard false-positive fix (separate commit de2a4f3 in ~/.kaplumba/dev/wt-harvest, branch agent/harvest)
Symptom: "fatal: model process footprint guard tripped: sample stale" killed runs A_3 (t5b, 15 min stall) and B_3 under swap/compressor pressure. Cause (runtime/engine/ProcessFootprintGuard.hpp): monitor() checked lastSampleNs_ staleness BEFORE sampling with kMaximumGapNs = 250 ms and a 100 ms period, so a descheduled monitor thread tripped on its own lateness without measuring memory.
Fix: monitor() always samples and enforces the 18 GiB limit first, then updates lastSampleNs_; the watchdog still catches a stuck sampler, with kMaximumGapNs 250 ms -> 5 s. Limit enforcement unchanged; guard stays mandatory.
Tests (dev/tests/engine/process_footprint_guard_test.cpp): testSlowSchedulingDoesNotTrip (sampler stalls 1 s once: must NOT trip), testStuckSamplerTrips (sampler stuck 6 s: MUST trip within 5.8 s), existing over-limit / sample-failure / real-growth tests kept. Passed: "process footprint guard tests passed".
Sabotage (restored the old pre-sample stale check and 250 ms gap): the new test failed with "guard tripped on a 1 s scheduling gap". Reverted with git checkout; the binary was rebuilt from the fixed source.
Build/run of the unit test (no Makefile target): `xcrun clang++ -std=c++20 -O1 -Iruntime -Idev/tests/engine dev/tests/engine/process_footprint_guard_test.cpp -o build/gt/pfg`, then run it with `nohup ... < /dev/null &` (the tool harness hangs if the child inherits stdout).
SPLASH_LOG_ALLOCS diagnostic committed separately as 39b4c0e.

## tg/s metric (tgs=0)
r95.py's `tgs` is decode_output_tokens/decode_wall_ms from /status metrics; this build does not report decode_wall_ms, so it is always 0. bench/agg.py now reports (a) server tg/s and tok/cycle (tau) parsed from the server's own "Done · ... N tok/s · M tok/cycle" log lines, (b) "t65" = tg/s after token 64 from SSE timestamps, (c) kept/ready/TTFT/footprint. The two tg/s sources agree within about 0.1 tok/s on t5b A_1. The MB/token field mb_tok is in KB, so divide by 1000.

## Why kept/ready here (~74/81%) differ from spec 38 (81.1/86.5%)
Same definitions (resident_hits/routed and (resident_hits+source_ready_hits)/routed, /status streamed_experts.decode deltas). Spec 38's numbers come from one 1024-token sampled request, seed 42, on a cold server. This harness runs 4 turns x 384 tokens with different topics, and per-turn deltas are averaged unweighted. Per-turn kept in A_1: 76.7, 75.0, 73.0, 73.6. Prefill is not in these counters. The workload difference is the likely cause; I did not run spec 38's exact request to confirm it.

## T5 interim (old binary, partial; superseded by the t5f rerun on the fixed binary)
t5b (floor-58 tables, 2 complete pairs, rep 3 killed by the guard bug): A kept 74.35 ready 81.37; B kept 75.05 ready 81.95; C kept 74.79 ready 81.69. Server tg/s A 15.64, B 15.55, C 15.77 (spread about +-0.2). Arena: A 8359 MiB 4187 slots, B 8336 MiB 4238 slots, C 8451 MiB 4296 slots. Footprint steady A 14.36 GB, B 14.33, C 14.32; peak about 15.2 GB for all. TTFT is the same as A for floor 58 (turn 1 about 4.0 s) but +20% for floor 40 (4.9 s), because prefill rows per command drop from 5 to 3.
Arm D (verify rows fixed2): server package copied to ~/.kaplumba/dev/harvest-server-copy with "fixed2" added to --verify-rows choices (wt-stack untouched); bench/r95.py takes per-arm R95_PYROOT and R95_VERIFY.
Final numbers: evidence/t5f (arms A B C D, 3 interleaved reps, same fixed binary).

## Real root cause of the "sample stale" kills: whole-machine sleep (2026-11-16)
The guard fix (de2a4f3) did not stop B_1 dying in t5f (04:17:12). `pmset -g log` shows the Mac in 15-minute "Maintenance Sleep" cycles (sleep 04:02:12 -> DarkWake 04:17:12 -> sleep 04:17:33 ...); the death timestamps (00:51:04 A_3, 01:07:00 B_3, 04:17:12 B_1) coincide with DarkWake, and the 15-min stalls inside runs are the sleep. Machine sleep stalls both guard threads and the clock jump makes the watchdog see a >5 s gap; no gap constant can tell sleep from a stuck sampler. The 5 s fix still stands (separate false positive from scheduling under pressure), but benchmarks must prevent sleep: runs now wrapped in `caffeinate -ims` (evidence/t5g). t5f aborted (evidence/t5f-sleep-aborted*). Possible follow-up for the guard: measure gaps with CLOCK_UPTIME_RAW (excludes sleep); not done, not in scope.

## T5 final (evidence/t5g, fixed binary 39b4c0e build, caffeinate, ABAB x3 fresh server per rep; no guard kills)
Metric sources: server "Done" lines (tg/s, tok/cycle) and SSE t65; kept/ready from /status decode counters; fp = footprint -f bytes (steady median of last 6 samples, peak).
| arm | slots / arena | kept % med [range] | ready % | server tg/s med [range] | tau tok/cycle | TTFT t1 / t4 s | fp steady / peak GB |
| A optimal | 4187 / 8359 MiB | 74.49 [73.64-75.10] | 81.43 [80.78-81.91] | 15.25 [15.22-15.38] | 2.35 | 4.02 / 4.90 | 14.36 / 15.26 |
| B byte-aware floor58 | 4238 / 8336 | 74.60 [74.54-75.69] | 81.44 [81.39-82.42] | 15.50 [15.50-15.55] | 2.45 | 4.17 / 5.34 | 14.34 / 15.24 |
| C B + --max-cache-disk 0 + 58 extra slots | 4296 / 8451 | 74.99 [74.92-75.10] | 81.85 [81.83-81.89] | 16.02 [15.68-16.07] | 2.40 | 4.15 / 5.19 | 14.32 / 15.22 |
| D fixed2 verify rows (A tables) | 4187 | 76.15 (3 runs, identical kept) | 83.16 | 14.22 [14.00-14.35] | 1.80 | 4.13 / 5.09 | 14.36 / 15.26 |
C vs A: +5.1% tg/s median, ranges do not overlap; kept +0.5 pt, ready +0.4 pt; footprint steady -40 MB, peak -40 MB (14.36->14.32 GB steady). B vs A: +1.6% tg/s (inside spread), kept +0.1 pt. D (fixed2): -6.8% tg/s, tau 1.80 vs 2.35, kept/ready higher only because fewer rows route fewer experts per token; not a win. Spec-48 acceptance (kept +1 pt) NOT met by B or C; coordinator's gate (tg/s >= +2%, footprint not higher, identity) is met by C pending identity.

## T5g partial result (coordinator, 2026-11-16 05:16; agent stopped by user redirect before D_3 + identity)
Server tg/s median [range], 3 reps (D 2 reps): A optimal 15.25 [15.22-15.38]; B floor-58 byte-aware 15.50 [15.50-15.55] (+1.6%, within noise);
C = B + --max-cache-disk 0 + extra slots 16.02 [15.68-16.07] (+5.0%); D fixed2 verify 14.29 [14.22-14.35] (-6%, ready 83.1% but tau 1.8).
Kept/ready: A .745/.814, B .746/.814, C .750/.819, D .762/.831. C needs user OK (disables SSD chat-state cache). Not deployed; parked by user ("leave that").
