# implementation notes — spec/ideas-25tps/52

## Coordinator facts (2026-11-16)
- Read first: spec 49 implementation_notes.md (expert-major prefill, lending, identity verdict, step log),
  spec 50 implementation_notes.md (peak 7.7 TFLOPS, dense kernels 90-94%, M64/KS64 negative, T6 gap explained,
  T8 gather finding, T7 dead-layer proposal), spec 51 implementation_notes.md (CPU co-compute; coordinator's).
- Drafter target layers: [5,15,25,35,45] (draft config dflash_config.target_layer_ids).
- Sonnet quota exhausted until 2026-11-21; this spec's agent runs on Opus.

## Agent session 2026-11-16 (implementer, Opus)

### Setup
- Worktree `~/.kaplumba/dev/wt-gpufloor` (branch agent/gpufloor from 1d92fa3), own `build/`. Build: `make -j8 build/splash build/splash.metallib`
  (~25 s warm; grep `error:` only). Frozen base binary + metallibs of 1d92fa3: `~/.kaplumba/dev/wt-gpufloor/build-base/`.
- Profiling binary `build-prof/` = 1d92fa3 + `bench/op_trace.diff` (local, NOT committed: MetalBackend.mm is the coordinator's file):
  `SPLASH_GPU_OP_TRACE=<file>` (needs SPLASH_GPU_OP_TIMES=1) splits every dispatch into its own encoder and appends
  `name dispatches gx,gy,gz us begin_ms` per encoder (grid 0,0,0 = indirect). `bench/trace_agg.py trace.txt` aggregates the paste window
  (per op, per (op, grid), GPU idle gaps by the op after them, union busy time).
- Harness: `bench/run.py` / `bench/ident.py` = spec 49's with (a) port 19052 (spec 49/51 use 19049: a shared port would talk to the
  other agent's server), (b) bounded busy wait (45 min, then the run fails), (c) WT = wt-gpufloor.
- Expert-major env for every arm: `SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048 SPLASH_PREFILL_GROUP_CHUNKS=3`
  (lending is built into 1d92fa3 under EXPERT_MAJOR; no extra env). The 4,699-token paste runs as ONE command of 3 chunks of
  1664/1664/1371 rows (sizePrefill balances: grid x 13/13/11 row tiles), not 2048/2048/603.

### T0 in-situ profile (evidence/t0: trace.txt, trace_agg.txt, optimes.txt, PROF_1/server.log; 1 rep, TTFT 16.85 s with tracing)
Paste timeline: TTFT 16.85 s = GPU window 15.54 s + ~1.3 s before it (request, lend of slots ~0.5 s, ...).
GPU window: **union busy 11.37 s, idle 4.16 s** (summed encoder time 12.28 s: 0.91 s is overlap, mostly moe_gather_rows_list
running concurrently with moe_expert_load: the gather's "536 ms" is ~90% overlapped, real cost 30-110 us per dispatch).
Idle gaps by the op after them: moe_expert_load 4.07 s in 497 gaps (= host step waiting for the subset's SSD reads), everything
else 0.1 s. Per layer: MoE phase span 170 ms of which 99 ms GPU busy (71 ms stall), non-MoE phase 153 ms fully busy.
Per subset (40 experts, 83 MB): SSD ~15 ms (5.5 GB/s) vs GPU ~8 ms (load 1.1 + 3 chunks x (gather, gate_up, down)) -> the MoE phase is
SSD-bound subset by subset, and the SSD idles during the non-MoE phase except for one subset (40 experts) of cross-layer read-ahead.
Read counters (status delta): read 41.78 GB, of which **speculative (cross-layer) read-ahead 5.44 GB, 100% counted unused**: a trailing
(empty) subset's stage() drops the next block's completed read-ahead groups ("a completed prediction for another block may have been
overwritten") and its subsetFinish re-plans and re-reads them; and resident-subset accounting counts kept groups unused.

Ranked recoverable time (floor per op: FLOPs at 7.7 TFLOPS or bytes at ~220 GB/s):

| item | now (s) | floor (s) | recoverable (s) | note |
|---|---|---|---|---|
| GPU idle in MoE phases (SSD-bound subsets) | 4.16 | ~0 | up to ~4 | needs reads during the non-MoE phase = buffer (~0.4-0.8 GB) -> lend from the arena |
| MoE expert gate_up + down (m32) | 4.40 | 2.9 (22.2 TFLOP live) | 1.2-1.5 | spec 50: M64/KS64 negative |
| pre-GPU host time (lend ~0.5 s, ...) | ~1.3 | ? | ~0.5 | measure with SPLASH_EXPERT_GROW_LOG |
| dense prefill all formats | 4.66 | ~4.3 | ~0.3 | 90-94% of peak; hc-down q80 N=320 K=10240 (grid 13x5 = 65 TGs) 0.56 s at 5.2 TFLOPS -> 0.15 s |
| layer 47 post-mixer for non-final rows (T4) | ~0.2 GPU + its 170 ms SSD-bound MoE phase | - | ~0.3 | |
| attention 0.59, GDN scan 0.40, indexer 0.34 | 1.33 | ? | ? | T3 |
| moe_expert_load | 0.48 | ~0.4 | <0.1 | spec 50 T2 already |
| hyper_connection_* | 0.37 | bandwidth | <0.1 | |
| router gguf_float_bf16_f32 | 0.17 | 0.06 | ~0.1 | 4.5 TFLOPS |

## Coordinator handover after the 15:16 system hang (agent session ended with the reboot; 2026-11-16 15:30)
- Cause of the hang: this harness and spec 51's s4.sh launched serve-native in the same second (pgrep race), two models in 24 GB.
  Both harnesses now take spec/ideas-25tps/bench_common/modellock.py (flock ~/.kaplumba/model-run.lock) in start()/stop().
- Agent's UNCOMMITTED work in wt-gpufloor (git diff: ExpertStore.cpp +241, ExpertStore.hpp, PrefillExpertMajor.hpp,
  Qwen4ExpTarget.cpp, QwenTarget.hpp, Runtime.cpp, ops/MoE.*), frozen builds build-c4, build-c5 (newest), build-sab1/sab2, build-t4:
  - SPLASH_PREFILL_CARRY_AHEAD=1: read-ahead keeps carried groups across plans (fixes the 5.44 GB dropped read-ahead), reads the
    block's later subsets then the next block's missing experts; one extra empty subset per command.
  - SPLASH_PREFILL_STAGING_PLACES=<n>: lendSlots also grows the expert staging to n places out of lent slots; staging shrinks back
    first on restore. Plane copies on SPLASH_RESIZE_COPY_THREADS (default 8) threads (lend copy ~0.43 s on one thread).
  - SPLASH_PREFILL_LIVE_LAST=1 (T4): last layer routes only each sequence's last row (MoeBuffers::liveRows); no blind read-ahead of
    the last block.
- Results so far (1 rep each, NOT identity-checked): t2a A (base EM) 16.73 s; t2a2 C (carry) 16.24 s; **t2a2 P320 (carry + 320
  staging places) 12.89 s = 365 tok/s, fp peak 15.09 GB** (base engine 15.26). t2b P160/P480 and t2c S320 never ran cleanly
  (load failures from low free memory, then the hang).
- Next (not started): chain_ident_t2.sh (greedy identity base vs build-c5 with CARRY+STAGING 480+LIVE_LAST, plus 2 sabotage builds),
  then ABAB >=3 vs base EM, P320/P480, with spec 51's CPU split (share 0.25) combined after merge.

## ident-t2 (coordinator ran the agent's chain_ident_t2.sh, 15:2x, under modellock)
- greedy 4 prompts: base (build-base, EM) == new (build-c5, CARRY_AHEAD + STAGING_PLACES=480 + LIVE_LAST), all md5 equal.
- sabotage: sab_carry -> server died at startup prefill "target prefill row is not finite"; sab_live -> chat4 md5 differs
  (faca6c...). Both detected. (What exactly each sabotage changes is not recorded by the agent; binaries in wt-gpufloor/build-sab*.)
- paste5k ttft (greedy): base 18.38 s, new 14.09 s.
- Combined worktree ~/.kaplumba/dev/wt-combo (branch agent/combo = 1d92fa3 + agent's WIP diff + 82d2daa CPU split), frozen build-x.
  T5a ABAB x3 (A base / N build-c5 / X build-x + CPU 0.25): bench/chain_t5a.sh -> evidence/t5a.

## T5a / T5b (coordinator, 2026-11-16 15:3x-15:5x, evidence/t5a, t5b; spec 52 run.py port 19052 under modellock)
- T5a ABAB x3 (followup, paste5k, paste8k): A base EM (build-base 1d92fa3) paste5k 17.64/18.03/17.65, paste8k 29.27/30.17/29.72,
  peak 15.35-15.36; N (build-c5, CARRY + STAGING 480 + LIVE_LAST) 13.04/14.89/13.47, 20.99/22.40/21.34, peak 15.50-15.59;
  X (wt-combo build-x = N + spec 51 CPU 0.25, timer-released scratch) 12.89/14.12/12.26, 20.83/21.91/FAIL, peak 15.60-15.74.
  Follow-up unchanged (~1.8-2.0 s turn 2/3) in all arms.
- X r3 paste8k: "fatal: model process footprint guard tripped: sample stale" (footprint flat 15.11 GB for >6 s before it: process
  stalled, not memory pressure; no jetsam/pressure log). Not reproduced in t5b XL x2. Cause unknown; candidate: the 1 s timer release
  (munmap + Metal buffer free on a utility queue) racing a command. build-x2 removes the timer (below).
- Peak footprint is reached at the END of paste8k (transient, first seen at t = TTFT), in every arm incl. base: it grows with context
  (KV/state of 7.2k tokens), so compare peaks within the same scenario only. Base-engine 15.26 was measured on paste5k only.
- T5b x2: N320 13.55/15.37, 21.29/23.77, peak 15.34 (= A); N480 13.74/13.68, 21.80/23.75, peak 15.41-15.46 (+0.08 vs A) -> 320.
  XL (build-x, staging 320, CPU 0.25) 12.85/13.16, 20.70/23.50, peak 15.50 (unlent CPU scratch +0.15).
- build-x2 (wt-combo, uncommitted): CPU split armed only in a command whose lend covers CpuPrefillSplit::kReserveBytes (160 MB,
  added to Runtime::sizePrefill's need); release() at Runtime::restoreLentSlots (next command start, before the slots return); no timer;
  conversion threads QOS_USER_INITIATED (was USER_INTERACTIVE). T5c: identity + ABAB x3 vs N320.

## T5c (evidence/t5c): X2 vs N320 x3, followup+paste5k+paste8k
- ident x2 (build-x2, staging 320 + CPU 0.25 lent): 4/4 md5 == base.
- paste5k N320 13.45/14.20/15.33 (med 14.20), X2 13.35/14.55/16.68 (med 14.55); paste8k N320 21.48/21.68/23.25, X2 21.04/22.62/23.50.
  Peak N320 15.46-15.53, X2 15.31-15.33 (the lent CPU reserve also lends slack). No freeze in 3 runs.
- Both arms drift slower r1 -> r3 (sustained runs; likely thermal/power). The CPU split no longer wins once the GPU is not stalled:
  on one SoC the CPU's SME load shares the package power with the GPU. CPU split stays OFF (default).
- Engine commit 7671542 (agent/gpufloor) = the agent's carry/staging/live-last work, verified.

## T6 profiles (evidence/t6 = with CPU 0.25, t6n = without; build-prof2 = wt-combo build-x2 + op_trace.diff; staging 320)
- t6n (no CPU): TTFT 13.08 s; GPU span 11.81 s, **idle 0.35 s** (was 4.16 s at T0): the MoE phase is no longer SSD-bound.
  Per op (ms): dense gguf_prefill q80 2104, q6k 1362, q5k 588, iq4xs 364, q4k 330, bf16 45, af4g64 39 (= 4.83 s);
  MoE gate_up_mixed 1920 + gate_up 1002 + down (m32_a) 1415 (= 4.34 s, floor 2.9 s) + expert_load 473 + gather_rows_list 472 +
  combine 84 + route 77; attention sparse 561; gdn_scan 417; block_indexer_score 356; hyper_connection ~360; router f32 168.
  Before the GPU: lend "pools resized" 0.49 s (7 GB plane copies) + staging 0.016 s; a paste right after a paste also pays the
  restore copy (0.42 s) at its start.
- t6 (CPU 0.25): TTFT 14.56 s. cpu_split_dequant_* costs **1.61 s of GPU** (q6k 896 ms: one thread per (column, 32-group), LUT
  per threadgroup, uncoalesced 64 B stores) and the GPU idles **1.13 s before prefill_gdn_prepare** (= waiting for the CPU
  host step at resume()). Net: the split as built is a wash. Redesign: CPU-side dequant from the quantized planes (no GPU cost),
  share sized so the CPU finishes first (~0.15).
- Remaining to 10.1 s (465 tok/s): ~3 s. Ranked: MoE expert kernels -1.0..1.4 (T1), gather fused into the expert kernel -0.4 (T2b),
  lend copy -0.4 (T7 coordinator), CPU split redesign -0.3..0.6 (spec 51, coordinator), block_indexer_score -0.2 (T3).
