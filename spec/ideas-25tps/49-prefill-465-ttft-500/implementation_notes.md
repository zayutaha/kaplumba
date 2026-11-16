# implementation notes — spec/ideas-25tps/49

## Facts at spec time (2026-11-16, coordinator)

- Expert weights: `~/.kaplumba/models/splash-iq3-packed/experts.{bin,idx}` — 73,728 idx lines
  (48 layers × 512 experts × 3 projections), 50.29 GB total. Arena ~8.2 GB resident (optimal table,
  4187 slots). Full model GGUF 84 GB (2 shards) under
  `~/Library/Application Support/Splash/models/.resolved/7dd3f7…/target/`.
- Streaming every non-resident expert once ≈ 42 GB / 4.3–4.8 GB/s ≈ 9–10 s → 465 tok/s needs
  ≥ ~4.5k tokens just to amortize reads, with full overlap. 5k paste budget = 10.75 s.
- Baseline follow-up (spec 48 evidence/t5g/A_1/server.log): input 459 cached 418 → TTFT 4.0 s;
  886/841 → 4.4 s; 1316/1267 → 4.9 s; first turn 37 tokens → 4.1 s. Each request logs
  `[alloc] 389.7 MB shared qwen-shared-prefill` and `[alloc] 101.9 MB shared qwen4-prefill-scratch`.
- Spec 42: prefill = 5 rows/command (min pool 58 slots, margin 8); ~65 ms/token; latency bound
  (~2.3 of 8 reader threads busy), not bandwidth bound.
- `Runtime::prefillPasses()` already = 48 (one pass per layer) when an ExpertStore exists and no ANE FFN.
- Spec 48 guard: Mac maintenance sleep stalls the process ~15 min → "sample stale" kills; run under
  `caffeinate -ims`. de2a4f3 fixes the guard's own-lateness false positive.
- Model processes: one at a time; check `pgrep -f "build/splash serve-native"` and
  `pgrep -f "stack/splash serve-native"` before starting; no lockf.

## Agent session 2026-11-16 (implementer)

### Setup facts
- Engine worktree: `~/.kaplumba/dev/wt-prefill`, branch `agent/prefill`, from 39b4c0e. Source is under `runtime/` (not repo root):
  `runtime/model/{Runtime.cpp,ExpertStore.cpp,RuntimeArenas.hpp,QwenTarget.hpp}`, `runtime/ops/MoE.{hpp,cpp}`,
  `runtime/engine/Scheduler.cpp`, `runtime/metal/abi/MoE.h`, `runtime/metal/kernels/shared/{moe.metal,moe_gguf.metal}`.
- Build: `make -j8 build/splash` in the worktree (own `build/`). Baseline binary frozen at `~/.kaplumba/dev/wt-prefill/build-base/`
  (39b4c0e build + its metallib; `build/` is overwritten by later builds). Baseline = production binary + SPLASH_LOG_ALLOCS + guard fix.
- Frozen paste corpus: `~/.kaplumba/dev/prefill-corpus/runtime` (git archive 39b4c0e). bench/run.py builds pastes from it so paste text
  does not change when the worktree is edited.
- Production env = `ENGINE_ENV` of `~/.kaplumba/bin/splash-chat`, imported by bench/run.py. bench harness: `bench/run.py` (followup / paste5k / paste8k, one
  fresh server per rep, ABAB arms `NAME:K=V;K=V`, `BIN=` per arm), `bench/ident.py` (greedy identity), `bench/ssdbench.py` (SSD ceiling).
- `pgrep -f serve-native` matches the shell that runs pgrep: use `pgrep -f '[s]plash serve-native'`.
- Tool sleeps are capped at 120 s per call; long waits via Monitor.

### Baseline observations (A_1 of evidence/t0, 1 rep, base binary 39b4c0e, production env)
- 465-token first turn (cold cache): TTFT 47.0 s. Follow-up turns (38-39 new tokens, cached 510/571): TTFT 4.0 s / 3.7 s.
- 4,699-token paste: TTFT 556.8 s = 8.4 pp tok/s. (target 465 = 55x). Scheduler: 1046 prefill batches for 5227 rows (5 rows/batch).
- /status after the 5k paste: streamed_experts.prefill read_bytes = 1.68e12 (1.68 TB read for ~5.2k prompt tokens), 775k expert reads = 31 full
  passes over the 24,576 experts; prefill hit_rate 0.61. Sustained SSD rate during prefill ~2.8-3.0 GB/s.
- Expert-major bytes bound: all 24,576 experts x 2.08 MB = 51.15 GB; 4187 resident slots (17%) -> ~42.4 GB to stream per command that routes everything.
  5k rows in ONE command => 42.4 GB / 4.5 GB/s = 9.4 s of pure read vs 10.75 s budget for 465 tok/s.

### T0 results (evidence/t0, 1 rep per scenario; base = 39b4c0e build, production env, caffeinate)
Harness `bench/run.py evidence/t0 1` (one fresh server; turn1 465-token cold, then two ~38-token follow-ups, then 5k and 8k pastes).
Only 1 rep of the pastes: a 5k paste takes 9.3 min and an 8k one 13.9 min on the base engine; the run-to-run spread of such long runs is small
relative to the 55x gap to the target. The follow-up TTFT was measured on turns 2 and 3 only (3.99 s, 3.75 s). ABAB x3 comes at T7.

| scenario | prompt tok | new tok | TTFT / prefill wall | pp tok/s | routed | read (expert reads) | read GB | prefill batches |
|---|---|---|---|---|---|---|---|---|
| turn1 (cold cache) | 465 | 465 | 47.0 s | 9.9 | 146,157 | 57,674 | 120.4 | 93 |
| follow-up 1 (cached 510) | 549 | 39 | 3.99 s | 9.8 | 11,843 | 4,919 | 10.2 | 8 |
| follow-up 2 (cached 571) | 609 | 38 | 3.75 s | 10.1 | 11,632 | 4,509 | 9.4 | 8 |
| paste5k | 4,699 | 4,699 | 556.9 s | 8.4 | 1,507,667 | 714,375 | 1,486 | 940 |
| paste8k | 7,179 | 7,179 | 832.3 s | 8.6 | 2,274,197 | 1,055,247 | 2,195 | 1,437 |
Footprint (phys_footprint via `footprint -p`): idle 14.22 GB, peak 15.26 GB, steady 14.98 GB (A_1 over the whole run incl. 8k paste).
Every base prefill is 5 rows per command (rows = (58-8)/10); 5k tokens read 1,486 GB = 35x the 42.4 GB the whole model streams once.

SSD ceiling (bench/ssdbench.py, F_NOCACHE, packed expert file, nothing else running, evidence/t0/ssdbench.txt):
8 threads: random expert-sized (2.2 MB) reads 5.56 GB/s, 8 MB sequential 6.61, 32 MB sequential 6.17; 16 threads: 6.94 / 6.86 / 5.53.
The engine's base prefill reads at 1,486 GB / 553 s = 2.7 GB/s (latency bound: one round of <=53 experts, then a GPU wait).

Floors:
- 5k paste, ONE command (every expert of every layer read at most once): missing bytes = (24,576 - 4,187 resident) x 2.08 MB = 42.4 GB
  (the block tables' union over 4.7k rows is ~all 512 experts a layer). At 6.5 GB/s that is 6.5 s; the 465 tok/s budget is 10.75 s (5k) / 17.2 s (8k).
  => A1 is NOT physically excluded by the SSD, provided one command holds all 5k rows (rows per command >= prompt) and the GPU hides under the reads.
  With 2 or more commands for the prompt, 2 x 42.4 GB / 6.5 = 13 s > 10.75 s: the 5k target needs a single command (memory: see plan).
- 40-token follow-up: base reads 9.4-10.2 GB per follow-up (8 commands x 48 layers x ~12.8 reads of 2.08 MB). One command's union of 38-39 rows is
  smaller than the sum (no re-reads), but 38 rows x 10 routes spread over ~150-250 experts a layer, of which only ~87 slots are resident:
  even 100 missing experts a layer = 100 x 48 x 2.08 MB = 10 GB = 1.5 s at 6.5 GB/s. 500 ms needs <= 3.2 GB = <= 32 missing experts a layer.
  The measured union (T2 run, em64) decides; expected verdict: A2 (500 ms) physically unreachable by the SSD floor, best case ~1.5-2.5 s (from 3.7-4.0 s).

### T2 smoke results (engine ec06375; evidence/t2, t3, t4)
- Identity (short, chat4, mid-516-token; greedy, --verify-rows all): base vs EM (SPLASH_PREFILL_EXPERT_MAJOR=1, ARENA_ROWS=64, CHUNKS=1) md5 equal on all three.
  CAVEAT: the 'mid' prompt answered in 2 tokens (weak); ident.py prompts were changed afterwards to elicit 48 tokens; base must be re-run for the 4-prompt + 5k identity at T2 close.
- Unit test: expert_store --subset-loads PASS (4 shapes); the full default expert_store run passes up to --stream-execution-modes, where
  'missing Metal function: moe_expert_gguf_sg' fails identically with the BASE metallib (pre-existing, not a regression).
- Speed (1 rep each, production env): 465-token cold turn 47.0 s -> 6.5 s (512-row cmds); follow-ups 3.99/3.75 s -> 2.0/1.93 s;
  4,699-token paste 556.9 s -> 15.8-16.1 s (297-315 pp tok/s) with ARENA_ROWS=2048, GROUP_CHUNKS=3 (one 4.7k-row command).
- Memory at 3x2048 rows: qwen-shared-prefill 1148.7 MB + qwen4-prefill-scratch 582.2 MB (base 389.7+101.9) => peak 16.6 GB vs base 15.26 (+1.34 GB). FAILS A4 until R4.
  512 rows x 1 chunk: 380.9+152.1 MB, peak 15.45 (+0.19).
- GPU floor (SPLASH_GPU_OP_TIMES, evidence/t3/optimes.txt): ~12.1 s attributed GPU time for the 4.7k paste (expert gate/up 2.96 s, down 1.44 s,
  dense q80 1.98, q6k 1.33, q5k .57, attention .55, repack .53, GDN .41 ...). => at current kernels the GPU alone caps pp at ~388 tok/s; 465 needs <=10.1 s.
- Per-layer picture: ~150 ms non-MoE GPU (SSD idle) + ~160 ms MoE phase (SSD-bound: 885 MB per layer vs 92 ms of expert GPU time) = 14.9 s.
  AHEAD_READERS 8/16, SSD_READERS 16, DEFER_AHEAD_WAIT 0: 16.14 -> 15.75-15.94 s (noise-level). Fix needs read-ahead buffer across the non-MoE phase (staging is only 220 MB).

### paste5k identity failure: root cause and fix (engine 565dced)
Symptom (t2b): 4,792-token paste, base "No"+EOS, em2048x3 EOS at once. Method: SPLASH_DUMP_TOPK (top-5 target logits of the first sampled row), evidence/t2c-t2g, ident.py --scen paste5k --ntok 1.
- Bisect by command size (all with expert-major): 256x1, 1024x1, 2048x1 are BIT-IDENTICAL (top-5 logits equal to 9 digits: 2665 17.6755066, 760 16.7265148, 9205 15.6813517);
  64x1: 17.874 (same ranking); base (5-row commands): 18.373 (same ranking, 2665/760/9205/9175/27775). 256x2, 256x3, 2048x2, 2048x3: DIFFERENT AND DIFFERENT FROM EACH OTHER
  (top token 9205 at 23.7, 23.0, 21.0; 2048x3: EOS 248046 at 15.79) => a chunk-count bug, not rounding.
- Forcing 8-row MoE tiles (SPLASH_PREFILL_MOE_TILE=8) gave bit-identical logits to the 32-row tiles: the MoE tile kernel is not the variable.
- SPLASH_PREFILL_EM_PER_CHUNK=1 (each chunk's subsets and routed work in turn, not the union) on the 516-token prompt: 256x2 == 256x1 bitwise; the union (default) differed => the union flow.
- Root cause: prefillGroupTensor (model/RuntimeArenas.hpp) makes only the MoE ROUTING scratch per chunk; groupedInput / expertIntermediate / expertOutput are one scratch the chunks SHARE,
  and the target's block output scratch (Qwen4Scratch::branch) is shared too. The original union path runs each step's routed work (gather, passes, combine) in turn and then its hyper-connection combine.
  My first subset flow gathered every step up front and combined every step at the end: step 1's gather/outputs overwrote step 0's, and step 1's combine overwrote step 0's branch.
  The unit test (steps with separate scratch) could not see it.
- Fix: expertOutput became a per-chunk (group) tensor (+ one chunk-size scratch per extra chunk); the gather is filtered by the subset tag (MoeGatherParams.tile_execution) and runs per (subset, step),
  next to that step's passes (groupedInput and the intermediate stay shared); the ordered combine moved out of addSubsetLoads into each step's addPrefillExperts (MoE::addCombine), so it is followed
  by that step's hyper combine before the next step's combine. Unit test now shares groupedInput/intermediate across the steps like the engine; sabotage (also sharing expertOutput) fails it: 'subset union ... output differs'.
- After the fix: 256x2 and 2048x3 top-5 logits are bit-identical to 256x1/1024x1/2048x1 (evidence/t2g).
- Logit gap to the BASE engine (5-row commands): top logit 18.373 vs 17.676 (-0.70), 760: 17.057 vs 16.727, 9205: 16.198 vs 15.681; ranking and top token equal. 64-row commands give 17.874. The logits move
  monotonically with the command's row count up to 256 rows and are constant above it, i.e. the dense/attention/GDN kernels reduce differently below ~256 rows: rounding-level, not a bug,
  but NOT bit-identical to base. Reported, not declared a pass; the greedy-text comparison of the 4 prompts (t2h) is the pass criterion with this caveat.

### T2 identity gate result (evidence/t2h, engine 565dced; greedy, --verify-rows all, 48 tokens)
short, chat4 (4 turns), mid (516 tok), paste5k (4,788 tok, "Summarize in three sentences..."): md5 of base == md5 of em2048x3 on all four (paste5k now 48 tokens, not 2).
Test has teeth: the pre-fix engine (t2b) FAILED this exact comparison on paste5k (EOS at the first token), and the 3-chunk first-token logits were visibly wrong (t2c). The top-5 logit gap to base
(rounding-level, 0.7 on the top logit, same ranking) is documented above; the identity here is at greedy-token level over 48 tokens x 4 prompts, not bitwise logits.

### Follow-up floor (A2) measured, memory experiment (t5), state at hand-off
- Follow-up under expert-major (512-row commands, evidence/t3/EM512_1): one command of ~38 rows routes 122 distinct experts a layer (5,878 routed over 48 layers), 72 missing a layer = 3,438 reads = 7.15 GB
  (base: 9.4-10.2 GB over 8 commands). 7.15 GB / 6.5 GB/s (SSD ceiling) = 1.1 s; measured TTFT 1.93-2.0 s (host-step work 1.2-1.3 s of it). => A2 (<500 ms) is NOT reachable without skipping/approximating
  experts or more RAM/SSD (all forbidden); the floor is ~1.1 s and the best demonstrated is ~1.9 s (from 3.75-3.99 s). Remaining gap 1.9 -> 1.1: read ahead across layers (below).
- Memory (A4) is NOT met: 3x2048-row scratch = 1528.7 MB shared prefill (+380 MB for the per-chunk expertOutput the fix needs) + 582.2 MB target scratch = 2.11 GB vs 0.49 GB base; peak 16.4-16.7 GB vs 15.26.
  Experiment evidence/t5 (SPLASH_EXPERT_SLOTS_BY_LAYER = optimal x0.8 (3,345 slots, 6,677 MiB) + SPLASH_EXPERT_DECODE_BYTES=9200M): with a by-layer table the store's capacityBytes equals the --expert-memory budget
  from load, so the shrink-before-prefill / grow-after-prompt machinery never fires ([grow] capacity=9646899200 >= target; no [shrink] line): the arena just stays 20% smaller (idle 12.5 GB) and the peak was still 16.4 GB.
  => R4 needs real work: either make loadCapacityBytes follow the table (so shrinkResident/growResident fire), or size the prefill arena per request (a 40-token follow-up should not allocate 2.1 GB: today every request
  allocates qwen-shared-prefill + qwen4-prefill-scratch at the geometry's chunks x rows) and shrink the arena by the delta for long pastes. Qwen4Steps (model/Qwen4Steps.cpp) fixes its chunk layout at construction.
- Overlap (T3): per layer ~150 ms non-MoE GPU with the SSD idle, then ~160 ms MoE phase that is SSD-bound (885 MB/layer vs 92 ms of expert GPU time). 220 MB of staging cannot bridge it. Idea not built: while the
  non-MoE part of a layer runs, the MoE scratch (groupedInput 160 MB + expertIntermediate + 3 x expertOutput 160 MB = ~700 MB) is idle; reading the next layer's experts into it (as a bigger staging, repacked from there)
  would let the SSD work during the non-MoE phase at zero extra memory. GPU floor of the 4.7k paste is ~12.1 s (388 tok/s); spec 50 (bit-exact GPU kernel speedups) owns lowering it.
- Identity: see 'T2 identity gate result'. Logit gap to base is documented; commands of >=256 rows are bit-identical to each other (rows/chunks do not matter), so changing the row/chunk budget later cannot change outputs.

### Identity verdict (coordinator-accepted 2026-11-16)
Identity is a TOKEN-LEVEL PASS: greedy output of the base engine and of expert-major (2048x3) has equal md5 on short, chat4, mid and the 48-token paste5k. The first-token logit shift against base
(top logit 17.676 vs 18.373, same top-5 ranking; 64-row commands 17.874) is a ROUNDING-LEVEL difference caused by the command's row count (kernels reduce differently below ~256 rows); commands of >=256 rows
are bit-identical to each other whatever their rows or chunks. It is not bitwise identity with base and is not claimed to be.

### T3/T5 work after the identity fix (engine 60fe921, 1d92fa3; cherry-pick ec98bef of spec 50's e157ed3)
- T3 overlap, MEASURED, mostly negative. Step log (SPLASH_PREFILL_STEP_LOG, evidence/t6/steplog_1): a subset stages 40 experts (staging 80 places / 2), the stage (SSD wait) costs 9-10 ms of every
  subset (8.2-10 GB/s effective incl. ahead hits), 3.07 s of the 16 s total; the GPU work of a subset is ~10 ms, a subset's reads ~13 ms => the MoE phase is SSD-bound per layer.
  More staging (SPLASH_EXPERT_STAGING_LANES=2/4, +220/+660 MB): 15.94 -> 15.24 -> 15.11 s. "Deep" read-ahead (SPLASH_PREFILL_DEEP_AHEAD=1: plan the layer's remaining experts once, keep the groups,
  cross-layer ahead leaves S places for demand): 16.5 s at 4 lanes, no gain (the staging holds only the first ~320 experts of a layer, the rest is still demand-read; the ahead cannot be topped up without a second batch).
  Kept as an env-gated experiment, default off. The idle-MoE-scratch-as-staging idea (the MoE scratch is idle during the non-MoE phase) was NOT built: the experts staged there would have to be repacked
  into slots before the subsets overwrite the scratch, so the gain is capped by the pool's slots (~80 experts/layer, ~1.2 s) and the staging/arena plumbing is invasive.
- Spec 50's finding fixed: the tag-filtered gather launched the full grid per subset. Now moe_gather_rows_list (host-written list of the subset's tiles + indirect grid): bit-identical (unit test
  --subset-loads PASS; sabotage: grid count minus one -> 78 FAILs). In situ: 527 ms (2,256 dispatches x 234 us) vs 713 ms before: the remaining cost is per-dispatch serialisation (each tiny dependent
  dispatch idles the GPU ~0.2 ms), not the grid; one gather per layer-chunk would need a per-chunk groupedInput (+160 MB per extra chunk). Total attributed GPU 12.69 s (spec 50 measured 13.01).
- T5 (a) per-request prefill scratch sizing: Runtime::sizePrefill sizes arena + Qwen4Steps scratch (configurePrefill) to the command's rows (never more than the geometry); nothing is allocated at load.
  A 40-token follow-up allocates 260.6 + 86.2 MB (base 389.7 + 101.9), a 4.7k paste 1333.8 + 485.2 MB. The memory plan reserves what the base engine's slot-limited prefill needed (RuntimeGeometry::from planning=true;
  planned 515.5 MB after discounting the per-chunk expertOutput copies).
- T5 (b) ExpertStore::lendSlots / restoreLentSlots: for a long command the scratch above the plan comes out of the arenas: slots dropped in proportion per streaming pool (floor experts-per-token x 4), the kept
  slots' planes copied pool by pool (440-530 ms to lend, 500 ms to restore; 642 experts dropped for a 4.7k paste). The restore happens at the NEXT command (decode or prefill), not in the completion
  callback: there the command's buffers still hold the prefill scratch and a restore peaked 0.8 GB above the plan. The existing decode-growth path (growExpertArena, target = the governor's decode budget)
  would also regrow the arena after a prompt, so it is skipped while slots are lent. A lend margin of 256 MB keeps the footprint under base.
  Result (evidence/t5/lend2_1, 1 rep): footprint peak 15.16 GB (base 15.26), steady paste window 15.2 GB; TTFT of the paste 17.2 s; tg/s on the 4-turn harness AFTER the paste 16.3 / 16.8 / 15.8 / 14.0 (base 15.6/15.8/15.0/14.5
  in spec 48); follow-up TTFT after the paste 2.3-2.9 s.
- Not built: T7 proposal (skip layer 47's post-mixer work for all rows but the last).
