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
