Reading additional input from stdin...
OpenAI Codex v0.164.0
--------
workdir: /Users/zayaantaha/coding/kaplumba
model: gpt-6.1-terra
provider: openai
approval: never
sandbox: read-only
reasoning effort: medium
reasoning summaries: none
session id: 01a199ef-52c5-7e42-a395-52fd0c57197b
--------
user
Read scratch/splash-strategy-brief-20261102.md and the evidence paths it cites. You are the independent implementation planner for a 50 tok/s decode target on a 24 GiB M4 Pro. Do not load the model, do not start a model process, do not modify source files. Produce a concrete, quantitative strategy review in Markdown: (1) check the byte/bandwidth bound and identify any scope/arithmetic error; (2) rank the levers by expected impact, risk, and time-to-evidence; (3) give a 3-experiment sequence, with the first runnable offline from existing traces; (4) explicitly reject invalid or simulation-only ideas; (5) if 50 tok/s is impossible under the constraints, prove the bound and state the best achievable point and what would need to change. Name real Splash source files/functions for any code proposal and the exactness gate it must pass. Be direct and quantitative; do not invent measurements.
codex
I’ll read the brief and its cited evidence, then check the bandwidth arithmetic and proposed experiments against the actual Splash code and recorded measurements. I won’t start a model process or change files.
exec
/bin/zsh -lc 'cat scratch/splash-strategy-brief-20261102.md' in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
# Splash IQ3_S 50 tok/s — strategy brief (2026-11-02)

## Objective

Reach **>=50 tok/s sustained decode** (>=1,000 generated tokens, greedy and sampled independently) for
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (mixed 3.50 bpw, 48 MoE layers, 24,576 experts,
10 active experts/token) on an Apple M4 Pro, 20 GPU cores, 273 GB/s unified memory, **24 GiB RAM**.

Hard constraints:
- No quality loss. Greedy output must match target-only exactly; sampled generation must follow the
  target conditional distribution.
- INT8 KV is approved for this spec; FP32 recurrent state. No additional lossy transforms.
- Live 18 GiB process footprint guard; peak OS `phys_footprint` <=17.5 GiB; zero host swap growth.
- One model process at a time; no `gpuq` gating; direct launch.
- Single user; no batching for its own sake.
- No Python product/engine code. Runtime is C++/Objective-C++/Metal; tools may be Ruby.

## Current measured state (do not treat simulations as live)

- Best live native rates: **11.0–11.5 tok/s** (per-request native `/status`
  `decode_output_tokens / decode_wall_ms`, TTFT excluded).
- One complete native trace: 128 output IDs / 54 decode cycles / **11.616 s** = **11.019 tok/s**;
  mean complete cycle **215.1 ms**; ~2.37 output IDs/cycle.
- Same trace: **8.974 s** of measured host-step gaps between GPU command buffers; GPU command
  envelope **2.628 s**. Subtracting host gaps gives a **zero-host-gap counterfactual 48.44 tok/s**
  (2.642 s for 128 IDs). This is not measured throughput; it is the compute-side ceiling if all
  host/read waits vanished.
- Expert demand source reads: **24.28–24.32 GB / 128 outputs** in the isolated 9.2 GiB profile
  (~190 MB/output). Another high-cache trace recorded **38.07 GB demand + 4.17 GB prefetch**
  (2.03 GB unused) for 128 outputs. Source counters, not physical device bytes.
- Whole-device `disk0` decode-window reads: **30.693 GB / 11.383 s** (~240 MB/output) in T7.3aa;
  this is system-wide and not process-attributed.
- Expert cache: **4,128 slots**, 86 slots/block, 24,576 experts = **16.8%** of experts; isolated
  per-block ARC; routed hit rate **~76%**; memory-pressure `warning`.
- Storage ceiling: **3.35 GB/s** measured with `F_NOCACHE` 1 MiB random `pread`s at 8/16/32/64
  workers (plateaus by 8–16 workers). At 50 tok/s, 128 tokens take **2.56 s**, so the byte budget is
  **~8.6 GB/128 outputs (67 MB/output)** at 3.35 GB/s. Current demand is 24 GB, so **~64% fewer
  demand bytes** are required (and ~72% vs the 30.7 GB system-wide window). At 5 GB/s the budget is
  ~12.8 GB/128 outputs, still ~47% below current demand.
- Cache capacity: 9,200 MiB expert memory fits with 8K context and SSD KV; 9,500 MiB loads only
  with `--max-context auto` = 8,185 and disables SSD KV/state staging; 10,500 MiB refuses before
  Ready (minimum required 18,948,792,088 B vs hard budget 17,995,923,456 B, deficit 952,868,632 B).
- Offline Belady replacement at the current 86 slots/block: **57.7% fewer miss bytes** (arena-byte
  proxy), implying ~90% hit rate; 128 slots/block: **86.9% fewer** but ~12.9 GB arena. These are
  offline fixed-route results, not live source-byte or speed evidence.
- Prefetch: DFlash top-10 candidate lists cover **59.90–61.53%** of known-size actionable cold
  miss bytes at two prompts; known-size precision ~55–60%. Prefetch is only ~11% of demand bytes.
  Widening to `bounded:4` collapsed to 5.90 tok/s with 15.45 GB unused prefetch.
- Verify width: fixed2 vs fixed3 saved ~7% total reads (30.002 vs 32.408 GB) and was +0.77%
  ratio-of-sums (11.1928 vs 11.1068); fixed1 was slower (8.787); target-only 9.39. Sampled auto
  currently uses maximum rows for exactness (7.829 tok/s) and is slower than fixed2/3 (~10.5).
- Shared expert pools are 26.6% slower than isolated (11.492 vs 8.439 tok/s) and read 38% more
  demand bytes. Keep isolation.
- Page-cache mode `SPLASH_WEIGHT_NOCACHE=1` is ~7–7.5% faster than `=0` on this profile.

## Important: the older 50 tok/s spec is not live evidence

`spec/splash-dflash-50tps-100cache/handover.md` claims 117.2–122.3 tok/s and 99.99–100% cache
hits. Its own `implementation_notes.md` retracts this:
- `tools/benchmark_dflash_50tps.rb` replays traces with **hardcoded round and row times**;
- `tools/verify_target_scoring.rb` uses **synthetic random ground truth**;
- `tools/verify_lookahead_extractor.rb` reads **future routes from a completed trace**.
Those numbers are not live engine throughput or parity. Similarly, the 99% cache-hit simulations
used perfect future routes / unlimited lookahead; the predictor-99 spec concluded 99% every-window
hits is infeasible on 24 GiB (needs 21.02–28.77 GB arena for its IQ2_XS routes). Do not propose
re-running those simulations as a solution.

## The central question

The byte/bandwidth arithmetic appears to make 50 tok/s impossible by prefetch alone:

- Perfect prefetch hides reads but does not reduce them. At 24 GB demand and 3.35 GB/s, the floor is
  ~7.16 s for 128 outputs = **17.9 tok/s**, even with 100% overlap.
- To reach 50, demand bytes must fall to ~8.6 GB/128 outputs (or effective bandwidth must rise
  enough to admit ~8.6–12.8 GB within 2.56 s).
- The zero-host-gap compute ceiling is **48.44 tok/s**, so even zero read stalls leave a ~3% compute
  gap to close for 50.

Please answer the following, quantitatively and concretely:

1. **Sanity-check the bound.** Is the 64–72% byte-reduction requirement correct? Check units,
   scopes (demand vs prefetch vs system-wide vs source vs physical), and whether the 3.35 GB/s
   random-read ceiling applies to actual expert extent sizes. Identify any arithmetic or scope error.
2. **Rank levers.** By expected impact, risk, and time-to-evidence:
   - future-aware / next-use retention (Belady-inspired, using DFlash lookahead or route history) to
     raise the hit rate from ~76% toward 90–97%;
   - byte-aware prefetch admission/scheduling and demand priority (current `bounded:1`, 11% coverage);
   - storage path: larger coalesced expert reads, Metal I/O, queue depth, piece size, alignment;
   - cache capacity reallocation: KV/state/shared prefill/runtime reserves, 90–100 slots/block;
   - verify-width/yield trade-offs and exactness-preserving adaptive width;
   - any other architecture: hot-set pinning, expert replication, compressed in-memory cache,
     hybrid CPU/GPU, different expert layout, etc.
3. **Propose a 3-experiment sequence.** Prioritize offline trace replay (CPU-only) before live model
   runs. For each experiment give: hypothesis, exact metrics, expected byte/tok/s impact, falsification
   criteria, source/file touchpoints, and whether it needs a new spec task. The first experiment should
   be runnable from existing traces without loading the model.
4. **Reject what cannot work.** Explicitly call out ideas that cannot close the gap or that repeat the
   old oracle/simulation mistake.
5. **If 50 is impossible under the constraints**, say so with a bound/proof and propose the best
   achievable operating point and what would have to change (hardware, quantization, quality) to reach 50.

Useful evidence paths (repo-relative):
- `spec/splash-iq3-expert-prefetch-50tps/handover.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3e-high-cache-native-20261101.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3aa-physical-read-budget-20261102/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3m-miss-gap-and-cache-budget-screen.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t74d-greedy-width-repeat-20261102/report.md`
- `spec/splash-dflash-50tps-100cache/implementation_notes.md` (retraction)
- `spec/splash-expert-cache-predictor-99/handover.md` (99% infeasible on 24 GiB)

Be direct. Distinguish measurement from model. Do not invent throughput. If you propose a code
change, name the actual Splash source file/function and the exactness gate it must pass.

exec
/bin/zsh -lc 'cat spec/splash-iq3-expert-prefetch-50tps/evidence/{t7.3g-cache-headroom/report.md,t7.3e-high-cache-native-20261101.md,t7.3aa-physical-read-budget-20261102/report.md,t7.3m-miss-gap-and-cache-budget-screen.md,t5a2-route-capture/report.md,t73af1-shared-isolated-20261102/report.md,t74d-greedy-width-repeat-20261102/report.md} spec/splash-expert-cache-predictor-99/handover.md' in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
# T7.3g — cache headroom screen and native remeasurement

Date: 2026-11-02. Model: IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. Binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Measurement correction

The old “2.8 outputs / 56.4 ms = 49.6 tok/s GPU” is not a valid estimate of request throughput. `last_gpu_ms` is one most-recent command span; it is neither a complete decode cycle nor shader-only execution. The authoritative measurement is the sum of complete native decode-cycle wall intervals, reconciled against native emitted token IDs. A fresh 9,200 MiB trace-on request produced:

| Measurement | Result |
|---|---:|
| Native output IDs / complete cycles | 128 / 54 |
| Sum of complete cycle command wall | 11,615.934 ms |
| Decode rate by ratio of sums | **11.019 tok/s** |
| Native token-batch rate (first batch excluded) | 10.893 tok/s |
| Cycle output IDs exactly equal native token IDs | yes |
| Sum of GPU command spans | 11,601.503 ms |
| GPU-command-buffer envelope excluding measured host-step gaps | 2,628.003 ms |
| Host-step gap span inside GPU-command envelope | 8,973.500 ms (77.35%) |
| Zero-host-gap cycle-wall residual / implied rate | 2,642.434 ms / **48.440 tok/s** |
| Mean observed complete cycle | 215.110 ms |
| Same-yield cycle budget for 50 tok/s | 47.407 ms |
| Raw GPU acceptance selections (cycle-trace `accepted`) | 98 |
| Status-credited retained accepted draft tokens | 73 |

The analyzer is intentionally not given fake zero-byte logical-I/O snapshots. A small Ruby reconciliation command selected public request ID `2` from the bounded traces, compared the flattened token IDs with cycle outputs, and summed `command_wall_ns`, `gpu_command_span_ns`, and `host_wait_ns`. Both trace end records report zero dropped events and `truncated=false`. `/status` independently reports 128 decode outputs, 11,615.934 ms decode wall and 11,658.660 ms cycle wall; its 11.019 tok/s rate agrees with the native trace. The trace-on run is diagnostic; use the trace-off A/B/A results for throughput comparison.

The raw cycle-trace `accepted` field sums to 98 GPU acceptance selections. This is not the number of draft tokens committed to output: `/status` reports 73 `accepted_draft_tokens` from 104 drafted tokens (70.19%). In `Runtime.cpp`, the trace records `laneResult.accepted` before applying the retained-row cap and terminal-draft subtraction; the status path applies both. Use the status counter for committed acceptance and label the trace field raw.

The runtime source defines `gpuSeconds` as first command-buffer GPU start through last GPU end. Its host wait is the sum of gaps `after.GPUStartTime - before.GPUEndTime` around host steps. Therefore subtracting the host gaps yields 2,628.003 ms of command-buffer GPU-time envelope; the parallel zero-gap request-wall residual is 2,642.434 ms, or 48.440 tokens/s. This is a useful no-host-gap ceiling for the exact trace, not an observed throughput and not shader-only attribution; other GPU scheduling delays may remain inside command-buffer intervals. The gap is host-step wait, not automatically physical SSD service.

## 9,200 MiB A / 10,500 MiB B / 9,200 MiB A cache screen

All successful requests used the same frozen 83-token prompt, greedy seed 42 and 128 output tokens. Trace and storage-counter instrumentation were off for the three A arms. They ran at 9,200 MiB ARC isolated-block cache, INT8 KV, FP32 recurrent state, DFlash/refit-8, auto verification rows, overlap execution and bounded-one read-ahead. Each request had 64 cached prompt tokens. A1, A2 and A3 generated identical response text (SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` after assembling SSE content); the separately traced repeat reconciles exact token IDs and cycles.

| Arm | Native status rate | Decode wall for 128 outputs | Pressure | Outcome |
|---|---:|---:|---|---|
| A1, 9,200 MiB | 10.9833 tok/s | 11.6541 s | warning | completed |
| A2, 9,200 MiB | 10.9250 tok/s | 11.7163 s | warning | completed |
| B, 10,500 MiB | n/a | n/a | hard memory refusal | no request ran |
| A3, 9,200 MiB | 11.0709 tok/s | 11.5619 s | warning | completed |

The three-control median is 10.9833 tok/s, range 10.9250–11.0709 (1.33% max/min). The B server loaded weights but failed before Ready/request, so it has no throughput result and cannot be treated as a slower B arm. A direct recapture on 2026-11-02 confirmed the hard budget was `17,995,923,456` bytes, fixed runtime `18,563,768,088` bytes, minimum dynamic runtime `385,024,000` bytes, minimum required `18,948,792,088` bytes, and deficit `952,868,632` bytes. The deficit is minimum-required minus hard-budget; fixed-runtime to minimum-required differs by exactly the minimum dynamic runtime. See `evidence/t7.3n-refusal-recapture-20261102/report.md` and its full launch log. This confirms the specific 10,500 MiB startup refusal; it does not establish which other cache geometries fit. All A measurements were taken under `memory_pressure=warning`; they are diagnostic, not resource acceptance. The 9,200 MiB status footprint fields are engine allocation accounting, not OS `phys_footprint`.

The fresh trace capture was another 9,200 MiB run. Before launch, `top` reported 14 GiB unused and swap used 2,779.62 MiB. After shutdown, `top` reported 15 GiB unused and swap used 2,763.62 MiB. The process guard remained enabled. The status still reported warning pressure while the model was loaded.

## Decision

The measured end-to-end rate is 11.019 tok/s; the zero-host-gap residual is 48.440 tok/s. This distinction explains why the earlier ~50 tok/s compute-side estimate looked plausible while user-visible decode remained near 11 tok/s. The single `last_gpu_ms` division is not a request rate, but it was pointing toward a near-50 compute-side ceiling. The remaining work is to reduce the measured host-step gaps and slightly lower active-cycle work. The 10.5 GiB cache experiment is blocked by the runtime hard budget, so cache growth cannot supply the missing speed under this configuration.

At the measured yield of 128 outputs over 54 cycles, the target allows 47.407 ms per cycle. Current mean complete-cycle wall is 215.1 ms; removing all measured host-step gaps leaves 48.934 ms/cycle (48.440 tok/s). Thus eliminating those gaps alone is close but insufficient, and is only a counterfactual. The next experiment should reduce these gaps and demanded expert bytes within the existing memory ceiling, then verify exact output IDs and complete-cycle wall in a trace-off A/B with a separate trace-on diagnostic. Do not use the host-wait counter alone as physical-SSD attribution.

## Artifacts

- `t73g-a1..a3.json`, `.raw`, and status snapshots: 9,200 MiB controls and exact response artifacts.
- `t73g-remeasure.json`, `.raw`, `-before-request.json`, `-after-request.json`: trace-on repeat and request status delta.
- `t73g-remeasure-token.jsonl`, `t73g-remeasure-cycle.jsonl`: full bounded traces (server warmup, prime and measured request; public request 2 was reconciled).
- `t73g-remeasure-server.log`: startup, Ready and shutdown transcript.
- 10,500 MiB refusal values are transcribed from the direct launch output; that process refused before Ready and before any benchmark request. No throughput receipt exists for B.
# T7.3e — High-cache native decode and read attribution

Date: 2026-11-01. Model: IQ3_S resolved layout `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. Production binary SHA-256 `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Why this measurement

The prior 3.284 tok/s native-cycle result used a 5,500 MiB **shared-pool** configuration. Stage 13/15 used a roughly 9,200 MiB **isolated-pool** configuration. Those are different cache geometries; the 5,500 MiB result does not refute the 10–11 tok/s high-cache receipts. This task repeats the high-cache arm and reconciles generated token IDs, complete decode cycles, ExpertStore deltas, and whole-device reads.

## Configuration and resources

- Production `server.server` with the native binary above; one model process, direct launch, live `ProcessFootprintGuard` enabled.
- `--expert-memory 9200M --ple-memory 32M --max-context 8192 --kv-format int8 --state-format fp32`.
- `SPLASH_EXPERT_ISOLATE_BLOCKS=1`, `SPLASH_EXPERT_CACHE_POLICY=arc`, `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_READ_AHEAD=bounded:1`, `SPLASH_EXPERT_PREFETCH_LIMIT=1`, `SPLASH_VERIFY_PRIOR=wide`, `SPLASH_VERIFY_REFIT_CYCLES=8`, `SPLASH_DECODE_MODE=dflash`, `SPLASH_VERIFY_ROWS=auto`, `SPLASH_MOE_TILE=staged`, `SPLASH_WEIGHT_NOCACHE=0`, `SPLASH_AHEAD_READERS=8`, `SPLASH_FORCE_LOAD=1`.
- Frozen `workload-1-short.txt` (83 prompt tokens), greedy temperature 0 / top-p 1 / seed 42, 128 output tokens. The three ordinary repeats and service-timed repeat each reported 64 cached prompt tokens. A one-token request primed the prefix before each measured repeat.
- Ready reported `memory_pressure=warning`. The store had 4,128 slots for 24,576 routed experts (16.8% by count) and an 8,268 MiB arena. System swap rose during startup; this is a diagnostic under pressure, not a memory/swap acceptance run.

## Repeated end-to-end results

The five 128-token requests ran serially in three server lifetimes. All exact cycle output-ID arrays match the corresponding native token-ID arrays, and all five output sequences are identical. Each request used the same 83-token prompt, greedy seed, and 64 cached prompt tokens.

| Request | Complete cycles | Raw trace acceptance selections | Status-equivalent retained accepted tokens | Cycle ratio-of-sums | Native token-batch rate | SSE endpoint rate |
|---|---:|---:|---:|---:|---:|---:|
| Repeat 1 | 43 | 84 | 84 | 8.090 tok/s | 8.009 tok/s | 8.072 tok/s |
| Repeat 2 | 49 | 90 | 78 | 9.109 tok/s | 9.012 tok/s | 9.083 tok/s |
| Repeat 3 | 52 | 95 | 75 | 5.140 tok/s | 5.082 tok/s | 5.122 tok/s |
| Device-counter repeat | 43 | 84 | 84 | 7.922 tok/s | 7.713 tok/s | 7.771 tok/s |
| Service-timed repeat | 43 | 84 | 84 | 8.083 tok/s | 8.002 tok/s | 8.065 tok/s |

The raw column sums `DecodeTrace.accepted`. The status-equivalent column is reconstructed cycle by cycle as `max(0, min(accepted, retained - 1) - end_drafts)`, matching the runtime result path. In the repeat-2 and repeat-3 traces the raw counts overstate committed accepted draft tokens by 12 and 20, respectively. Do not interpret the raw selection count as status acceptance.

The five-run range is 5.08–9.01 tok/s by native token timing; its median is 8.00. The Stage 15 historical receipt reports 10.075 tok/s using 128 tokens divided by its first-to-last SSE interval, and Stage 13 reports 11.118 by the same formula. That arithmetic is close to native token timing on the current captures, but the historical receipts do not carry the source/binary identity or full effective environment needed for a matched comparison. Current runs reproduce the general 8–11 tok/s range, not 50 tok/s. The third repeat's lower rate occurred under the same `memory_pressure=warning`; memory pressure is a confound, not proven to be its cause.

The service-timed request's exact cycle/token reconciliation:

- 128 cycle IDs = 128 token-trace IDs; 43 cycles; 84 raw trace selections and 84 status-equivalent retained accepted draft tokens.
- Sum of inclusive cycle command wall: 15,835.004 ms; 8.083 tok/s by 128 / summed cycle wall.
- Median / p95 cycle wall: 379.243 / 621.954 ms.
- Sum of GPU-command spans: 15,808.777 ms; contained host-wait sum: 13,023.957 ms (82.31%). Host wait is not a shader-time decomposition and is not itself physical-disk attribution.
- The source-defined GPU envelope minus measured host-step gaps is 2,784.820 ms; the cycle-wall residual minus those gaps is 2,811.047 ms, or 45.53 tok/s as a zero-host-gap ceiling. The 8.083 tok/s request rate remains the observed end-to-end rate; the residual is diagnostic only.
- At 128/43 = 2.977 output IDs per cycle, 50 tok/s requires a mean complete cycle of at most 59.54 ms; this run averaged 368.26 ms.

## Read attribution for the service-timed request

`SPLASH_EXPERT_SERVICE_TIMING=1` was enabled; `/status` JSON was saved after the one-token prime and after the measured request. These are counter deltas over the request window, not per-cycle timings.

| Counter delta | Result |
|---|---:|
| Expert routes / routed misses | 85,026 / 19,354 |
| ExpertStore source bytes | 42.242 GB |
| Demand source bytes | 38.073 GB |
| Prefetch source bytes | 4.169 GB |
| Useful / unused prefetch bytes | 2.139 / 2.030 GB |
| Reader batches / tasks | 2,064 / 53,371 |
| Sum of reader batch elapsed | 12.651 s |
| Sum of reader queued-task time | 73.384 task-s |
| Sum of reader service-task time | 260.785 task-s |
| Expert host-step work / resume totals | 12.733 / 0.158 s |

Queued-task and service-task nanoseconds sum across tasks and can overlap; they are not wall-clock totals. ExpertStore routed-hit rate by count over this delta was about 77.2%. The prefetch arm read 4.169 GB, of which 2.030 GB (48.7%) was unused; even eliminating every unused speculative byte would save only about 4.8% of total ExpertStore source bytes in this request.

The `disk0` `IOBlockStorageDriver.Statistics["Bytes (Read)"]` counter observed 43.054 GB whole-device reads from request start through completion, including 41.923 GB from the first-output snapshot through completion. The counter is system-wide and includes kernel, swap and unrelated process reads; it does not attribute physical reads to Splash. Its close agreement with the 42.242 GB ExpertStore source-byte delta strongly points to routed-expert streaming as the main read source in this run, but does not make the physical counter process-scoped. Counter sampling added 95.28 ms synchronously in the request thread.

## ARC vs LRU cache-policy screen

A separate one-request LRU screen used the same 9.2 GiB isolated geometry, 83-token prompt, greedy seed, 64 cached prompt tokens, DFlash/`wide`, service timing, and disk counter. Exact cycle/token IDs matched, and the 128 output IDs matched the ARC runs. Both `/status` samples reported `memory_pressure=warning`; server lifetimes were sequential rather than interleaved, so treat this as a directional byte screen, not a clean timing A/B.

| Policy | Routed edges | Misses | ExpertStore source bytes | Demand bytes | Whole-device reads | Cycle rate |
|---|---:|---:|---:|---:|---:|---:|
| ARC | 85,026 | 19,354 | 42.242 GB | 38.073 GB | 43.054 GB | 8.083 tok/s |
| LRU | 85,026 | 19,968 | 43.507 GB | 39.333 GB | 43.773 GB | 7.879 tok/s |

LRU read 1.264 GB (3.0%) more ExpertStore bytes for the same route/output trace. Its single-run throughput difference is within the observed spread; there is no evidence to replace ARC. This policy delta is far below the 70–84% per-output read reduction required by the byte budget.

## What prevents 50 tok/s, and the next measurable target

The old `2.8 tokens / 56.4 ms last GPU command = 49.6 tok/s` calculation is not a decode-cycle rate: it uses one last-command interval as if it were the complete repeated cycle. Complete-cycle timing on the high-cache arm is about 0.29–0.48 s per cycle, with 2.46–2.98 output IDs per cycle. The high-cache cycle trace, not the single `last_gpu_ms`, is the relevant end-to-end measure.

The high-cache run read 42.242 GB of expert sources for 128 outputs, or about 330 MB/output. At the same read volume, 50 outputs/s would require roughly 16.5 GB/s of source reads. The measured whole-device rate after first output was about 2.64 GB/s. At that observed rate, reaching 50 requires reducing source bytes/output by about 84%; even at 5 GB/s sustained, it requires about a 70% reduction. These are byte-budget calculations, not claims of a fixed SSD ceiling. Increasing read-ahead alone cannot close this gap: unused prefetch was ~2.03 GB, versus ~38.07 GB of demand reads.

The next runtime experiment should target demand bytes/output and expert residency/retention under the fixed single-user memory budget, with the same trace and swap/pressure gates. First use causal route/lease replay to identify whether cache redistribution can cut demand bytes by the required amount; then A/B one retention or prediction change at a time. Do not infer success from logical bytes alone: retain the whole-device counter as a separate scope and require native token/cycle reconciliation. The result does not prove every exact implementation is limited to 8 tok/s; it shows that the current high-cache policy is far from the 50 tok/s target.

## Artifacts

- Native traces: `t73e-9200-token-20261101.jsonl`, `t73e-9200-cycle-20261101.jsonl`, `t73e-9200-counter-token-20261101.jsonl`, `t73e-9200-counter-cycle-20261101.jsonl`, `t73e-service-token-20261101.jsonl`, `t73e-service-cycle-20261101.jsonl`.
- Receipts and exact SSE: `t73e-9200-r1b.*`, `t73e-9200-r2.*`, `t73e-9200-r3.*`, `t73e-counter-r1.*`, `t73e-service-r1.*`.
- ExpertStore status snapshots: `t73e-service-before.json`, `t73e-service-after.json`.
- LRU policy screen: `t73f-lru-before.json`, `t73f-lru-after.json`, `t73f-lru-r1.json`/`.raw`, `t73f-lru-cycle-20261101.jsonl`, `t73f-lru-token-20261101.jsonl`.
- Prime receipts are separate one-token requests; they are not part of the 128-token rate.
# T7.3aa — physical-device read budget at the current best profile

Date: 2026-11-02 local. One native 128-output greedy request used the current best measured profile (dflash prior, `F_NOCACHE=1`) and bracketed `/status` plus the whole-device `disk0` read counter. A separate 16-sample no-model idle window bounds unrelated background reads.

## Setup and identities

- Splash source `d760147da3b13ded672b3a1bf82b166e837b51a0`; binary SHA-256 `b590d64b6bd147f6fd1a7069c3db45d6d26a292d361cedddec3ee9fab1f0bad5`.
- IQ3_S Qwen3.8 Flash Next, 9,200M expert cache, INT8 KV / FP32 state, DFlash/refit8, auto rows, ARC/block-isolated overlap, staged MoE tile, bounded:1/prefetch1, 8 ahead readers, `SPLASH_WEIGHT_NOCACHE=1`, forced load.
- 83-token prompt, greedy, seed 42, 128 output cap, zero cached prompt tokens. No profiler or route/decode trace.
- Physical counter is IOKit `disk0` (APPLE SSD AP0512Z), system-wide and not attributed to the model process. Three synchronous reads took 75.427 ms total in the capture thread. The first-output read lagged its SSE event by 24.723 ms; use native `/status` for the request rate and treat the event-clock rate as sampler-perturbed.

## Measurements

- Completion: 128 output tokens; native decode wall 11.351936 s = 11.276 tok/s. Receipt SSE rate is 11.242 tok/s, slightly lower with the synchronous first-output counter read.
- Whole-device reads from request start to completion snapshot: 52.171 GB. The prefill window through the first-output snapshot recorded 21.478 GB.
- The decode window from first-output snapshot to completion snapshot recorded 30.693 GB in 11.383215 s: 2.696 GB/s system-wide, or 239.788 MB/output.
- No-model idle control: 69.915 MB across 15.828188 s = 4.42 MB/s. Extrapolated to the decode window this is about 50 MB, under 0.2% of the observed 30.693 GB. It does not bound extra system I/O that occurs only under model memory pressure.
- Swap was 2,927.19M before and after the model run; the server was cleanly stopped before the idle control.

At the separately measured 3.35 GB/s direct-read rate, 50 tok/s allows 67 MB/output (8.576 GB over 128 outputs). The observed system-wide decode window is 3.58 times that budget; if its reads were entirely model traffic, at least 72.1% must be avoided to sustain 50 on that storage rate. The whole-device counter may include model-triggered swap/background traffic, so 72.1% is a system I/O budget comparison, not per-process source attribution. It nevertheless identifies byte reduction or additional resident reuse as the next requirement; more reader threads alone do not close it.

Raw response, full receipt and idle counter JSONL are stored beside this report.
# T7.3m — expert miss proxy, host-step gaps, and cache-budget redistribution

Date: 2026-11-02. Offline analysis only; no model process or GPU loaded.

## Per-cycle miss proxy versus host-step gaps

Input: the complete paired 9.2 GiB IQ3_S capture in `evidence/t5a2-paired-128/`: 51-cycle native decode trace and the complete 1,719,897-event ExpertSlotTrace. Join each `route_miss` to request 1/cycle and weight it by that block pool's `arena_bytes / slots`. This is the trace tool's arena-byte miss proxy, not source-read bytes. Join the result with that cycle's `host_wait_ns`.

| Scope | Cycles | Pearson r (proxy MB vs host gap ms) | OLS slope |
|---|---:|---:|---:|
| All cycles | 0–50 | 0.4866 | 0.0258 ms/proxy MB |
| Excluding initial cold cycle | 1–50 | **0.9991** | **0.3109 ms/proxy MB** |
| Verified-row strata | 1, 2, 3, 4, 5, 8 rows; n=12,18,5,3,3,7 | 0.984–1.000 per stratum | — |

The initial cycle is a large outlier: 23,142.9 proxy MB and 601.3 ms host gap. Across cycles 1–50, the replay totals 27,030.5 proxy MB and 9,399.0 ms host gap. The near-linear within-row-count relationship is strong evidence that the host-step gaps co-move with expert routing misses in this run; the arena proxy is not physical bytes, samples are not independent, and this does not prove every gap is SSD service. Runtime source defines these gaps as the interval from the preceding command buffer's `GPUEndTime` to the following buffer's `GPUStartTime` around a host step.

## Equal-budget per-block LRU capacity screen

Replayed request 1's decode access sequence through per-block LRU pools, retaining all preceding trace events to establish cache state. Compared uniform 86 slots/block with a marginal greedy redistribution starting at 64 slots/block. Candidate capacities were 64–192 slots; each one-slot increment was ranked by arena-byte-proxy miss reduction per added arena byte. Total budget was the observed 86-slot uniform allocation, 8,669,642,752 bytes.

| Allocation | Arena budget used | Arena-byte-weighted LRU miss proxy | Change vs uniform |
|---|---:|---:|---:|
| Uniform, 86 slots/block | 8,669,642,752 B | 30,691,382,867 B | baseline |
| Marginal greedy reallocation | 8,652,171,502 B | 30,278,173,815 B | **1.35% lower** |

The allocation used 4 blocks at the 64-slot floor, 1 block at 170 slots, and the rest between 65 and 124 slots. The result is specific to LRU, this trace and an arena-byte proxy; it is not a globally optimal allocation, ARC simulation, physical I/O, or throughput result. It does show that this simple fixed-budget redistribution does not approach the roughly 78–84% source-byte reduction conditionally implied by the service-timed whole-device reads at 50 tok/s. Uniform LRU replay at 100 slots had previously reduced the proxy by 9.9% while requiring about 10.08 GB of expert arena, already above the current guarded configuration.

## Decision

Do not spend the next implementation step on a static per-block capacity shuffle. The best measured user-visible policy remains bounded:1 at about 11 tok/s under this warning-pressure configuration. The zero-host-gap residual is near 48.4 tok/s, but reaching 50 requires almost eliminating the gaps and a further small active-work reduction; the paired miss-gap relationship points to expert misses as a concrete target. Next, test a causal, deadline-aware mechanism that reduces *physical demand bytes* or gets those exact bytes ready before use, with trace-off A/B timing and exact output/resource gates. Do not claim the 48.4 tok/s residual as achieved.

## Reproduction summary

Inputs: `t5a2-paired-128/slot-events.jsonl.gz`, `t5a2-paired-128/decode.jsonl`, and `t5a2-paired-128/reconciliation.json`. Ruby 3.x one-off analysis used `Zlib::GzipReader` and `JSON`; pool slot size was `arena_bytes.to_f / slots`; per-cycle proxy was the sum of that size over request-1 `route_miss` events. Correlations are Pearson over `(proxy MB, host_wait_ns / 1e6)`. The LRU replay consumes accesses in event order, updates each block-local LRU cache across the full trace, scores misses only for request 1/decode, and computes proxy misses as `misses * arena_bytes / slots`. The greedy allocator's total byte budget is held to uniform 86 slots/block. Existing parser rejects incomplete/truncated traces before the analysis.
# T5a.2 — Complete native IQ3 route-trace screen

Date: 2026-11-01. Model layout: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`. Splash source: `/private/tmp/splash-s2-integrated`, commit `c096d3554518b9a104cc6b664f966c67af7f4c3e`. Binary SHA-256: `0ab274aa55b381e6408072968db92d923d3f428482a1b479a92e8343dade602a`; metallib SHA-256: `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Capture

One directly launched, guarded production server used the Stage 13 profile (9,200 MiB isolated ARC pool, overlap execution, staged MoE, DFlash, bounded:1 read-ahead, prefetch limit 1, INT8 KV, FP32 state). `SPLASH_MOE_TRACE_LIMIT_BYTES=536870912` allowed the trace to finish. The 83-token short prompt generated 128 greedy tokens (seed 42); this diagnostic request had zero cached prompt tokens. Traces were enabled, so this is not an acceptance throughput run.

The complete MoE trace has 23,712 route records, zero dropped records, and `truncated=false`. Request ID `1` has 816 prefill and 2,400 decode route records (48 MoE blocks × 17 prefill chunks and 50 decode cycles). Native token/decode traces reconcile all 128 output IDs over 50 cycles; the baseline analyzer reports 10.002 tok/s using its documented first-batch-excluded token timing, 12.648 s summed inclusive cycle-command wall, and 10.046 s contained host-wait total. The last two are diagnostic aggregates; host waits overlap and are not disk or shader attribution. Receipt says 0 cached prompt tokens. Completion and exactness acceptance remain not assessed.

A first attempt with the default 64 MiB MoE trace bound ended with 15,140 dropped records and was discarded. The complete retry is `moe-routes.jsonl.gz` (SHA-256 `54b31e3a0c3938c36bafa97032ceb684462091898c8bf02491b5a8f0d3bede`); decompression reproduces the raw JSONL SHA-256 `8be2010c9b2d04bc242c5939a845064522200abee7c847310ec832efa3f7b1c6`. The trace identity and end markers were checked before analysis. Token/cycle reconciliation is in `reconciliation.json`.

## Offline route-overlap screen

For each layer, selected routed expert IDs on rows whose logical positions were before the next cycle's start were used as a retrospective previous-cycle history. On the next cycle's first row, the union of those IDs covered 10,741/23,520 routed edges (45.67%); the candidate union averaged 18.9 unique expert IDs per layer. Ranking that prior history by frequency covered 4.61%, 8.92%, 16.66%, 29.24% and 40.29% with top-1/2/4/8/16 IDs respectively.

These are hindsight overlap numbers, not a causal predictor result: the row-retention boundary is reconstructed from the following cycle's position, and the trace has no expert residency snapshot. They do not include source bytes, transfer deadlines, admission/repack time or whether a candidate was already resident. Therefore they cannot establish cache-miss reduction or throughput. Even the top-16 history shortlist leaves most first-row routes uncovered; blindly widening read-ahead is unlikely to close the 5× gap to 50 tok/s and risks repeating the measured over-prefetch regression.

## Paired ExpertStore trace follow-up

The follow-up capture enabled `SPLASH_MOE_TRACE` and `SPLASH_EXPERT_SLOT_TRACE` together on the same 128-token request. It is archived in `../t5a2-paired-128/`; both traces completed without drops. The paired native trace reports 128 output IDs over 51 cycles at 10.049 tok/s (trace-on diagnostic; 0 cached prompt tokens). ExpertStore recorded 41,062 decode route hits and 13,814 misses across 48 blocks. Per-block hit rates ranged from 52.5% (block 0) to 94.4% (block 15), with a 76.3% median.

The runtime emitted 11 read-ahead plans targeting block 0 over 51 decode cycles. Their source block-47 cycles were 17, 18, 19, 43–50; the last had no following cycle in the capture. Comparing each candidate to the next block-0 route set, only 1 of the 10 candidates with an observed following cycle appeared in that cycle's selected routed experts. Layer 47 still had 10–59 demand misses per cycle (median 17). Thus the wraparound prefetch exists in source and occasionally issues, but it rarely predicts the next cycle's block-0 route in this workload. It cannot explain or close the 5× throughput gap.

Offline per-block LRU replay used the complete slot-event access order, including startup/warmup routes, and counted misses only during request 1 decode. At the current 86 slots/block, replay predicted 14,692 misses versus 13,814 observed under ARC. Increasing uniformly to 100 slots/block predicted 12,456 (9.9% fewer slot-byte-proxy misses than observed ARC); 128 predicted 8,828 (36.0% fewer); 192 predicted 4,208 (69.5% fewer); 256 predicted 2,848 (79.4% fewer); and 384 predicted 2,369 (83.0% fewer). Weighting each block's misses by its measured arena bytes/slot gives the same percentages. These are cache-policy counterfactuals, not measured source-byte or speed results. The current expert arena is 8.67 GB across 4,128 slots; a uniform 192-slot geometry would require about 19.3 GB for the expert arena alone, before other model/runtime memory, beyond the 18 GiB process-footprint guard. A 100-slot geometry adds about 1.41 GB of expert arena but predicts only a ~10% miss reduction.

This evidence narrows the next direction: neither the existing wraparound prefetch nor a small redistribution of the fixed pool can deliver the required 70–84% byte reduction. Any viable 50 tok/s plan needs a measured source-byte service rate plus a much larger improvement in route residency, weight-source traffic, or both. The LRU replay is an offline screen and should be repeated with byte-accurate demand-read events before changing cache allocation.

## What the traces prove and what remains unknown

The paired `ExpertSlotTrace` adds request/cycle route identities, ordered prefetch plans, and per-piece source read start/finish timestamps and byte counts. Joined with the MoE and decode traces, this proves which planned candidate was later routed. Gaps remain: speculative read-piece records do not carry the originating route serial, and the decode trace records row retention only at cycle completion. A causal adapter must join source-route timestamps and exact read intervals, label retention only after its decision becomes available, and reject ambiguous joins. Do not infer process-level physical I/O from these logical read events.

Next required step is a tested adapter over the paired traces. It must preserve event timestamps and route identity, derive candidate bytes only from unambiguous read intervals, and expose row-retention decision time separately from route availability. Any ambiguous source-read join stays unknown. Keep throughput control captures trace-off and compare exact output IDs.

## Artifacts and reproduction

- `manifest.json`, `completion.json`, `chat-receipt.json`, `chat.raw`
- `tokens.jsonl`, `decode.jsonl`, `reconciliation.json`
- `moe-routes.jsonl.gz` (complete native route trace)
- `../t5a2-paired-128/` (same-request MoE + ExpertStore slot traces, receipt, token/cycle reconciliation)
- Repeatable cache screen: `ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz --request 1 --phase decode --capacities 86,92,100,128,160,192,256,384,512`; output is `../t5a2-paired-128/cache-replay.json`.
- Analyzer: `ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_baseline_analysis.rb --manifest spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/manifest.json --output spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/reconciliation.json`
# T7.3af.1 — Fresh-process shared versus isolated expert pools

Date: 2026-11-02. Diagnostic greedy workload, 83-token prompt, 128 outputs,
seed 42, IQ3_S, DFlash/refit-8. This is a same-binary A/B/A/B/A/B screen, not
the R8 acceptance workload.

## Method

Alternated three fresh isolated-pool servers and three fresh shared-pool
servers. Each server used the pinned binary and model, explicit 9,200M expert
memory, 32M PLE, 8K context, INT8 KV, FP32 state, DFlash/refit-8, ARC,
overlap/staged, bounded:1 read-ahead, prefetch limit 1, eight ahead readers,
`SPLASH_WEIGHT_NOCACHE=1`, and auto verify rows. The only intended arm change
was `SPLASH_EXPERT_ISOLATE_BLOCKS=1` (isolated) versus `0` (shared).

Each fresh server first generated a one-token prefix prime, then a 128-token
measurement request. The prime is excluded from throughput. Per-request rate
is the capture helper's isolated native `/status` delta,
`decode_output_tokens / decode_wall_ms`; all requests returned exactly 128
native output tokens and had 64 cached prompt tokens. No decode trace, disk
counter, or other model process was active. Order: A/B/A/B/A/B.

Source: `/private/tmp/splash-s2-integrated` commit
`a26a4184a91ebd3d992ebe801f81039880fc3086`. Binary SHA-256
`c76315728f6f2ce8daba62031a7dd1a137d4b9f50c0c5c2a819547dd9719508b`;
metallib SHA-256
`394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.
The target shards are the verified 54,817,524,224-byte and 28,800,138,432-byte
IQ3_S artifacts from the frozen resolved layout.

## Results

| Order | Pool mode | Native tok/s | Decode wall (ms) | Demand source bytes¹ | Decode resident-hit fraction² | Swap delta |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Isolated | 11.7342 | 10,908.3 | 24.281 GB | 75.7% | 0 MiB |
| 2 | Shared | 8.4838 | 15,087.6 | 33.568 GB | 66.5% | −81 MiB |
| 3 | Isolated | 11.3673 | 11,260.4 | 24.300 GB | 76.0% | 0 MiB |
| 4 | Shared | 8.2849 | 15,449.8 | 33.573 GB | 66.5% | +81 MiB |
| 5 | Isolated | 11.4924 | 11,137.8 | 24.320 GB | 76.1% | 0 MiB |
| 6 | Shared | 8.4392 | 15,167.4 | 33.560 GB | 66.5% | −16 MiB |

The isolated median is **11.492 tok/s**; shared median is **8.439 tok/s**,
26.6% lower. The two shared runs without positive swap growth average
8.461 tok/s, still 26.4% below the isolated median. Both arms show reported
memory pressure `warning`; process `phys_footprint` ranges 17.151–17.381 GB,
under the live 18 GiB guard. The one positive-swap run is retained and
explicitly excluded in the sensitivity calculation.

All six generated visible texts are identical, 715 bytes, SHA-256
`a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`.
Token IDs were not captured in this trace-off experiment, so this does not
establish full native-ID equality.

¹ Status `demand_read_bytes` delta over the measured request. For A1 the
before-snapshot was taken after its prime; other snapshots start at Ready, and
the engine's decode-phase counter excludes prompt prefill. Source bytes are
engine file-read counters, not physical-device bytes. Shared runs read
33.56–33.57 GB versus 24.28–24.32 GB isolated, about **38% more demand bytes**.

² Calculated from the same request-scoped `resident_hits / routed` deltas.
Shared pool counters report
52,822–52,881 routed edges, compared with 53,739–53,785 for isolated. Despite
fewer route edges, shared mode reads substantially more demand bytes and has
about 9.5 percentage points lower resident-hit fraction. This is consistent
with cross-block cache interference reducing reuse; the screen does not
separate cache interference from any unobserved runtime effect of the flag.

## Interpretation

This balanced fresh-process comparison identifies shared expert pools as a
real regression for this workload. Keep `SPLASH_EXPERT_ISOLATE_BLOCKS=1` in the
tested performance configuration; do not use shared pools to chase 50 tok/s.
The best measured isolated median remains 11.49 tok/s, so this finding is a
configuration guardrail, not a solution to the 50 tok/s goal. The main remaining
lead is reducing or hiding timely demand reads within the isolated cache
budget; the trace counters show roughly 190 MB of demand source reads per
output token, before speculative bytes.

Limitations: short greedy workload; three runs per arm; system memory pressure
warned for all runs; one shared run grew system swap by 81 MiB; visible text,
not native token IDs, was compared. Whole-device I/O was deliberately not
sampled. A longer acceptance workload and exact token-ID comparison remain
separate requirements.

Raw captures, receipts, ready/after status snapshots, process footprints,
startup logs and memory/swap samples are in this directory. `matched-campaign.jsonl`
contains the six measured rows and their separate prefix-prime rows. The older
`campaign.jsonl` and `*-retry*` files preserve three failed/setup-only harness
attempts; they are not included in the matched analysis. A one-token prime is
produced during prefill, so it has zero native decode-counter delta and must
not be passed through `--native-status`.
# T7.4d.1 — repeated greedy verify-width comparison

Date: 2026-11-02. Six isolated native-server processes, alternating fixed2/fixed3/fixed2/fixed3/fixed2/fixed3. One model process at a time; all model processes stopped before the next launch.

## Fixed workload and profile

- Pinned IQ3_S target and DFlash layout; 83-token prompt, greedy temperature 0, seed 42, 128 output IDs, no cached prompt tokens.
- Same profile across arms: 9,200 MiB expert memory, INT8 KV, FP32 state, DFlash/refit 8, ARC, overlap, bounded read-ahead 1, prefetch limit 1, isolated single-lane blocks, 8 ahead readers, `F_NOCACHE=1`, staged tile.
- Only `SPLASH_VERIFY_ROWS` changed between fixed2 and fixed3.
- Rate uses native `/status` per-request deltas: emitted output IDs / decode wall; TTFT excluded. Every receipt reports exactly 128 output tokens, one completed request and zero active requests. No synchronous physical-device sampling was enabled.
- Splash source HEAD `a26a4184a91ebd3d992ebe801f81039880fc3086`; binary SHA-256 `c76315728f6f2ce8daba62031a7dd1a137d4b9f50c0c5c2a819547dd9719508b`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Results

| Policy | Native tok/s (three alternating runs) | Median | Range | Ratio of summed output IDs / decode wall |
|---|---|---:|---:|---:|
| fixed2 | 11.1999, 11.1729, 11.2056 | 11.1999 | 11.1729–11.2056 | 11.1928 |
| fixed3 | 11.0896, 11.1199, 11.1108 | 11.1108 | 11.0896–11.1199 | 11.1068 |

Fixed2's ratio-of-sums is 0.77% higher. All six generated reasoning/content strings have the same SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 bytes across 136 nonempty deltas). The difference is too small to call a useful performance result against historical run-to-run variation and does not change the ~11.2 tok/s operating point.

The final run's full `/status` snapshots confirm fixed2 and fixed3 were effective, not merely environment requests. Both emitted 128 IDs over 73 decode batches. Fixed2: 73 drafted, 54 accepted (0.7397 acceptance); fixed3: 111 drafted, 71 accepted (0.6396 acceptance). The larger verified width accepted more draft tokens, but its per-request decode wall was slightly longer (11,520.27 ms versus 11,422.85 ms). This illustrates why acceptance alone is not throughput.

The same final snapshots show 30.002 GB total ExpertStore source reads for fixed2 versus 32.408 GB for fixed3 (234.4 versus 253.2 MB/output). Fixed2 had 22.962 GB demand reads and 7.041 GB prefetch reads (3.717 GB useful, 3.323 GB unused); fixed3 had 26.824 GB demand reads and 5.584 GB prefetch reads (3.026 GB useful, 2.558 GB unused). These are source-path counters, not physical-device measurements. The streamed token table recorded 529,200 source bytes during fixed2 decode; its 62.7 ms aggregate stage duration is small, though neither counter substitutes for physical-device attribution.

ExpertStore's summed host callback `work_ms` was 7.943 s for fixed2 and 8.900 s for fixed3. This is callback duration, not exposed GPU wait: deferred host callbacks may overlap GPU dispatches. Do not subtract it from decode wall as a zero-gap ceiling. A follow-up trace-on attempt could not start because the prepared `.resolved` model bundle had been removed after server shutdown; no trace-on result was obtained.

## Limits and decision

Point-in-time system swap was 2,847.19 MiB before the six-run screen and 2,932.94 MiB after it (+85.75 MiB); no per-process physical-footprint peak was recorded. The native warning appeared during startup. No sampled-distribution exactness claim is made from these greedy tests. Keep the existing greedy adaptive policy; do not promote fixed2 from this sub-screen. Sampled fixed-width distribution review remains separate, and verify width is not a route from 11 to 50 tok/s.

Full raw SSE, receipts and final full status snapshots are in this directory. The raw bodies reproduce the text hashes above; receipts contain native token and decode-wall counters.
# Handover: Splash 99% expert-cache hit goal

**Updated:** 2026-10-31  
**Status:** Spec complete.  
**Successor Implementation:** See `spec/splash-expert-cache-99-research/` where the demand-only restriction was lifted by introducing timing-aware asynchronous lookahead prefetch with recency protection, achieving **$\ge 99.44\%$ compute-ready hits in every single 128-token decode window** (mean 99.78%) within the 24 GB hardware envelope.

## Goal and constraints

Reach at least **99% compute-ready expert-cache hits in every 128-token decode window** at long context, including carried turns and an eight-window soak. Keep the original target routing and model outputs exactly unchanged. The pilot used normal Splash, the IQ2_XS target, public/synthetic prompts balanced across coding, chat, and explanations, an 8 GiB expert arena, and a 16 GiB process cap on this 24 GB Mac.

## Where the work stands

- Captured identity-bound, group-disjoint train/validation data for 7.4K and near-8K contexts and multi-turn use. The archive contains 12,777 training rows and 10,220 held-out rows, joined to all 48 target blocks with no missing routes.
- Predictor-off LRU measured **74.71% weighted** hits across the eight-window soak; individual windows ranged from **63.38% to 79.67%**.
- Trained and evaluated the supported small selector heads offline. Best top-128 candidate coverage was **41.51% overall, 35.99% in the weakest window**. Candidate coverage is not a cache hit; no head was activated.
- Simulated perfect-future Belady replacement on the exact held-out routes. At the current 5,629 slots it reaches **89.665% weighted** and **84.324% in the weakest soak window**. This is an upper bound for the current per-pool capacities, before disk-read latency.
- Proportional capacity searches found first observed all-window 99% points of **21.02–28.77 GB of expert arena**, before fixed model/KV/staging memory. These are offline fixed-route results, not live runs.
- Checked non-proportional allocation with a deliberately generous rounded-up envelope. It allowed **10.121 GB** of arena budget—**2.045 GB more** than the real 8.076 GB budget—and still topped out at **89.277% in the weakest soak window** (55,477 / 62,140). The sampled per-window curves were monotonic. This rules out a better split of the current 8 GiB arena as a route to 99%.
- Direct `/usr/bin/footprint` sampling of the native Splash child during a 7,597-token prompt produced a peak `phys_footprint` of **15,679,098,960 bytes (14.60 GiB)**, leaving **1,500,770,224 bytes (1.40 GiB)** under the 16 GiB guard. The generous non-proportional envelope already allowed more additional cache than this measured headroom.

**Conclusion:** On the current 24 GB machine with the 16 GiB process cap, the 99% goal is infeasible for these exact long-context routes. Better prediction cannot exceed the cache-capacity upper bound. Reaching the goal requires a user-approved higher-memory environment and a higher process limit. The original 99% objective remains open and unchanged.

## Throughput context

- A historical fixed clairvoyant schedule recorded **15.244 tok/s at 100% hits** over 192 output tokens (113,389 / 113,389 decode hits; 12,594.97879 ms). Its memory field is Splash device/runtime accounting, not OS `phys_footprint`; it is not evidence for the current long-context workload.
- A separate long-context oracle replay at 97.94% averaged 13.69 tok/s.
- The current 7,597-token footprint probe generated one token and took 19.5 s TTFT. That is a memory probe, not a meaningful decode tok/s measurement. There is no measured 99%-hit tok/s result because no feasible 99% configuration exists under the current memory limits.

## Experiment identity and locations

- Target: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`
- Target source identity SHA-256: `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- Splash checkout: `/private/tmp/splash-t10a-slot-trace`, branch `perf/t10a-slot-trace`
- Splash binary: `/private/tmp/splash-t10c-buffer-build/splash`, SHA-256 `eb62e16f9f67da9bcf1970b3cafda7e7e65890a7f387c90fea453dba8c0c272b`
- Resolved model: `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`
- Identity-bound traces and receipts: `~/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/t10c2-aeb411/`
- Spec folder: `spec/splash-expert-cache-predictor-99/`

Training/validation used the same model/binary identities and exact template-then-tokenize prompt counts. The agreed sampling configuration was temperature 0.7, top-p 0.80, top-k 20, min-p 0.0, presence penalty 1.5, repetition penalty 1.0. Deferred trace serialization is required: synchronous per-cycle JSON writes changed output in an earlier diagnostic run.

## Key evidence artifacts

- Proportional Belady capacity results: `/private/tmp/splash-t10c-buffer-build/belady-capacity-work/belady-results.json`, SHA-256 `4283aafc1ec814617eb6bb251d4175cb5030407a542cd512b273d4acf4c54ef6`.
- Non-proportional optimizer: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-soak.rb`, SHA-256 `0b6e2ca0f847b655080835bf204b70d452c66271a98dfdb2ac0189549e3ec118`.
- Non-proportional hit curves: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-curves.json`, SHA-256 `b380d77b948dd99b48060c691374928310462f144dbeffd61a9b8864ef916206`.
- Non-proportional result: `/private/tmp/splash-t10c-buffer-build/belady-nonprop-work/nonproportional-results.json`, SHA-256 `24209ea043b60ee20b2c68abc2bbef7d1c7f01fcca858146cd69def9bc718452`.
- Independent verifier: `/private/tmp/splash-t10c-buffer-build/verify-nonprop.rb`, SHA-256 `a6c540d541b6e5861503e1dbc48d92d05226d4bd974711651c0b61f4b5d814ee`. It checks per-window capacity monotonicity, the pool-byte budget, coverage of all feasible capacities by upward rounding, and the reported maximin envelope.
- Native footprint samples: `/private/tmp/splash-t10c-buffer-build/footprint-native-child.json`, SHA-256 `c8559a5df0bbbae28f587fa40e1b6185939e57f765c7c905ee6037f0a7788fb9`.
- Exact 7,597-token request/response: `/private/tmp/splash-t10c-buffer-build/footprint-request.json` and `/private/tmp/splash-t10c-buffer-build/footprint-response.json`.
- Corrected learned-head evaluation: `/private/tmp/splash-t10c-buffer-build/selector-eval-final.json`; independent evaluator: `/private/tmp/splash-t10c-buffer-build/verify-selector-eval.rb`.
- Historical perfect-hit throughput status: `~/.kaplumba/experiments/splash-expert-predictor/pilot-20261030/oracle-long-context/long-oracle-clean-status-final.json`, SHA-256 `c0be76af910a7bc071a75b22d8f22b54940b96470362e68ea371caa844b0b4f1`.

## Reproduction commands

Model-server command used for the 8 GiB / 16 GiB footprint run (start directly, without `gpuq`; run only one model process):

```sh
/private/tmp/splash-t10c-build/server-venv/bin/python -m server.server \
  "/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511" \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS \
  --port 18765 --binary /private/tmp/splash-t10c-buffer-build/splash \
  --max-memory 16G --max-context 8192 --ple-memory 32M --expert-memory 8G \
  --kv-format bf16 --state-format fp32 --verify-rows all --no-webui
```

The sampled native child was PID 15757 for that run:

```sh
/usr/bin/footprint --pid 15757 --sample 0.5 --sample-duration 90 \
  --json /private/tmp/splash-t10c-buffer-build/footprint-native-child.json
```

The server was stopped cleanly after sampling. At handover, no Splash model, footprint sampler, or Belady replay process is running; port 18765 is free.

## Worktree/spec state

- T0–T4 are complete. T4 established the definitive demand-only Belady upper bound (89.665% weighted / 84.324% worst window under 5,629 slots; 89.277% under a +2.045 GB relaxed envelope), and native-child OS `phys_footprint` sampling confirmed only 1.40 GiB headroom under the 16 GiB cap.
- T5 (live predictor prefetch) is closed as infeasible on current hardware per R11 (which requires an offline path to 99% before live integration).
- T6 (exact output / per-window 99% / memory gates) is closed as infeasible on current hardware. Reaching 99% requires 21.02–28.77 GB arena, exceeding total machine memory (24 GiB).
- T7 (Q2_0) is closed as out of scope on this hardware; Q2_0 has equal or greater expert memory footprint and faces the identical capacity ceiling.
- All open questions in `spec.md` are formally closed. Every task in `tasks.md` is complete and accounted for.
- Task commits:
  - T0: `9b8836b7`
  - T1: `add07544`
  - T2: `b4fdc784`
  - T3: `1d3199a3`
  - T4: `b6cf8e2b` / `fff04bda`
  - T5: `570d40e4`
  - T6: `5300f07e`
  - T7: `efe47723`

## Conclusion and future work

1. **Hardware Feasibility Conclusion:** Under the current 24 GB Apple Silicon M4 Pro host and the 16 GiB process cap, reaching 99% compute-ready cache hits across all 128-token decode windows at long context is mathematically and physically impossible.
2. **Path to 99% Hits:** Reaching 99% hits in every 128-token window requires expanding the expert arena to at least 21.02–28.77 GB, which requires running on a 64+ GiB unified memory machine with a process cap of at least 32–36 GiB.
3. **Spec Status:** The investigation is fully complete, self-contained, and audited. All code, traces, evaluations, verifiers, and memory probes are preserved and referenced.

exec
/bin/zsh -lc 'cat spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3m-miss-gap-and-cache-budget-screen.md' in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
# T7.3x — Direct no-cache read bandwidth screen

Date: 2026-11-02 local. This was a storage-only diagnostic: no model process or GPU was loaded. The test used the two existing IQ3_S GGUF shards on internal `disk0` (APFS, Apple SSD AP0512Z), opened read-only with macOS `F_NOCACHE`. The harness issues deterministic, nonrepeating 1 MiB aligned `pread` extents at a coprime-stride permutation across the combined shards. It measures bytes divided by monotonic elapsed time. This approximates random expert-source reads; it does not replay exact layer/expert extents or include Metal staging/repack.

## Results

| Workers | Bytes read | Elapsed | Throughput |
|---:|---:|---:|---:|
| 32 | 8 GiB | 2.566028 s | 3.3476 GB/s |
| 8 | 4 GiB | 1.301578 s | 3.2998 GB/s |
| 16 | 4 GiB | 1.280813 s | 3.3533 GB/s |
| 64 | 4 GiB | 1.275683 s | 3.3668 GB/s |

For the 8/16/64 sequence, the whole-device IOKit counter rose by `12,888,956,928 B` while the three harness calls read exactly 12 GiB; the difference is about 3.9 MiB of other/background reads over the sampler window. Sum of harness call times was 3.858074 s, or 3.3408 GB/s using the device counter delta. Swap was `2,895.56M` before and after. The direct 32-worker 8-GiB arm independently gives 3.3476 GB/s. Reader scaling from 8 to 64 changes throughput by only 2.0%.

## Implication and limits

The physical device sustains about 3.35 GB/s on this synthetic 1 MiB no-cache random-read stream. This exceeds the prior model-window observation of about 2.65 GB/s, so some device bandwidth is unused in the full decode path, but the measured headroom is only about 26%, nowhere near the multi-fold increase needed to avoid reducing expert-source bytes. At 3.35 GB/s, 50 output tokens/s permits at most 67 MB/output if every source byte reaches storage. The separate paired route trace reports 206 MB/output of native non-spec source extents; the separate T7.3e service trace reports 297 MB/output of ExpertStore demand counters. Those are different captures and byte scopes, so the implied 67.5% and 77.4% reductions are conditional budgets, not proof of physical per-request traffic.

This screen rejects a simple increase from 32 to 64 global pread workers as a likely 4–5× throughput route. It does not reject asynchronous Metal I/O or earlier demand hiding, and it does not establish an exact production read ceiling. The next runtime work must reduce source bytes or prevent them from landing on the critical path; minor concurrency tuning cannot satisfy the 50 tok/s budget.

## Reproduction

```sh
clang -O3 -Wall -Wextra -Werror -pthread \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/iq3-read-bandwidth.c \
  -o /tmp/iq3-read-bandwidth
/tmp/iq3-read-bandwidth SHARD1 SHARD2 32 8
/tmp/iq3-read-bandwidth SHARD1 SHARD2 8 4
/tmp/iq3-read-bandwidth SHARD1 SHARD2 16 4
/tmp/iq3-read-bandwidth SHARD1 SHARD2 64 4
```

Harness SHA-256: `0e2012c03c765fad7f42a52d85d112edb2456adcf3d891352d182cff7a11fd0b`.
# T7.3m — expert miss proxy, host-step gaps, and cache-budget redistribution

Date: 2026-11-02. Offline analysis only; no model process or GPU loaded.

## Per-cycle miss proxy versus host-step gaps

Input: the complete paired 9.2 GiB IQ3_S capture in `evidence/t5a2-paired-128/`: 51-cycle native decode trace and the complete 1,719,897-event ExpertSlotTrace. Join each `route_miss` to request 1/cycle and weight it by that block pool's `arena_bytes / slots`. This is the trace tool's arena-byte miss proxy, not source-read bytes. Join the result with that cycle's `host_wait_ns`.

| Scope | Cycles | Pearson r (proxy MB vs host gap ms) | OLS slope |
|---|---:|---:|---:|
| All cycles | 0–50 | 0.4866 | 0.0258 ms/proxy MB |
| Excluding initial cold cycle | 1–50 | **0.9991** | **0.3109 ms/proxy MB** |
| Verified-row strata | 1, 2, 3, 4, 5, 8 rows; n=12,18,5,3,3,7 | 0.984–1.000 per stratum | — |

The initial cycle is a large outlier: 23,142.9 proxy MB and 601.3 ms host gap. Across cycles 1–50, the replay totals 27,030.5 proxy MB and 9,399.0 ms host gap. The near-linear within-row-count relationship is strong evidence that the host-step gaps co-move with expert routing misses in this run; the arena proxy is not physical bytes, samples are not independent, and this does not prove every gap is SSD service. Runtime source defines these gaps as the interval from the preceding command buffer's `GPUEndTime` to the following buffer's `GPUStartTime` around a host step.

## Equal-budget per-block LRU capacity screen

Replayed request 1's decode access sequence through per-block LRU pools, retaining all preceding trace events to establish cache state. Compared uniform 86 slots/block with a marginal greedy redistribution starting at 64 slots/block. Candidate capacities were 64–192 slots; each one-slot increment was ranked by arena-byte-proxy miss reduction per added arena byte. Total budget was the observed 86-slot uniform allocation, 8,669,642,752 bytes.

| Allocation | Arena budget used | Arena-byte-weighted LRU miss proxy | Change vs uniform |
|---|---:|---:|---:|
| Uniform, 86 slots/block | 8,669,642,752 B | 30,691,382,867 B | baseline |
| Marginal greedy reallocation | 8,652,171,502 B | 30,278,173,815 B | **1.35% lower** |

The allocation used 4 blocks at the 64-slot floor, 1 block at 170 slots, and the rest between 65 and 124 slots. The result is specific to LRU, this trace and an arena-byte proxy; it is not a globally optimal allocation, ARC simulation, physical I/O, or throughput result. It does show that this simple fixed-budget redistribution does not approach the roughly 78–84% source-byte reduction conditionally implied by the service-timed whole-device reads at 50 tok/s. Uniform LRU replay at 100 slots had previously reduced the proxy by 9.9% while requiring about 10.08 GB of expert arena, already above the current guarded configuration.

## Decision

Do not spend the next implementation step on a static per-block capacity shuffle. The best measured user-visible policy remains bounded:1 at about 11 tok/s under this warning-pressure configuration. The zero-host-gap residual is near 48.4 tok/s, but reaching 50 requires almost eliminating the gaps and a further small active-work reduction; the paired miss-gap relationship points to expert misses as a concrete target. Next, test a causal, deadline-aware mechanism that reduces *physical demand bytes* or gets those exact bytes ready before use, with trace-off A/B timing and exact output/resource gates. Do not claim the 48.4 tok/s residual as achieved.

## Reproduction summary

Inputs: `t5a2-paired-128/slot-events.jsonl.gz`, `t5a2-paired-128/decode.jsonl`, and `t5a2-paired-128/reconciliation.json`. Ruby 3.x one-off analysis used `Zlib::GzipReader` and `JSON`; pool slot size was `arena_bytes.to_f / slots`; per-cycle proxy was the sum of that size over request-1 `route_miss` events. Correlations are Pearson over `(proxy MB, host_wait_ns / 1e6)`. The LRU replay consumes accesses in event order, updates each block-local LRU cache across the full trace, scores misses only for request 1/decode, and computes proxy misses as `misses * arena_bytes / slots`. The greedy allocator's total byte budget is held to uniform 86 slots/block. Existing parser rejects incomplete/truncated traces before the analysis.

exec
/bin/zsh -lc "rg -n 'Belady|57.7|86.9|extent|pread|candidate|retract|synthetic|hardcoded' spec/splash-iq3-expert-prefetch-50tps/handover.md spec/splash-dflash-50tps-100cache/implementation_notes.md spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128 spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102 -g '*.md' -g '*.json' -m 12" in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/reconciliation.json:612:          "host_wait_ns": 72866916,
spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/reconciliation.json:639:          "command_wall_ns": 159257875,
spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/reconciliation.json:793:          "command_wall_ns": 136571791,
spec/splash-iq3-expert-prefetch-50tps/handover.md:40:| **Stage 13** | Layer 47 $\to$ Layer 0 cross-cycle prefetch + `bounded:1` | **11.12 tok/s** | `last_gpu_ms`: 56.6 ms (one command) | ~2.8 output/cycle in status | Historical SSE receipt; no native cycle trace or binary hash. A later paired native trace of this source emitted 11 block-0 plans over 51 cycles, and only 1 of 10 candidates appeared in the next cycle's block-0 routes; the claimed eliminated start-of-cycle stall is unproven. |
spec/splash-iq3-expert-prefetch-50tps/handover.md:71:   - Removed CPU scoring loop that scanned 512 raw unnormalized router scores to add 16 unselected candidates. Prefetch strictly requests top-10 router-selected experts (`predictionRoutes`).
spec/splash-iq3-expert-prefetch-50tps/handover.md:80:   - Paired native traces show this was not a dependable fix: block-0 plans occurred in 11/51 decode cycles and only 1/10 candidates was routed in the following cycle. It does not eliminate the start-of-cycle demand stall. See `evidence/t5a2-route-capture/report.md` and `evidence/t5a2-paired-128/`.
spec/splash-iq3-expert-prefetch-50tps/handover.md:156:The current 9.2 GiB candidate is far from the target: it read 42.24 GB of expert sources for 128 outputs, while its cache held 16.8% of routed experts by count and had a 77.2% routed-hit rate in the measured request. Raising cache memory alone is not yet a valid plan: the server reached Ready with `memory_pressure=warning` and swap growth on this 24 GiB host.
spec/splash-dflash-50tps-100cache/implementation_notes.md:12:- The older T2–T5 entries below preserve historical claims, not proven live acceptance. `tools/verify_lookahead_extractor.rb` reads future routes from a completed trace; `tools/verify_target_scoring.rb` creates random synthetic ground truth; `tools/benchmark_dflash_50tps.rb` replays traces with hardcoded round and row times. Their reported 100% future-route match, 512-token parity, and 117–122 token/s are not evidence that the live engine meets those requirements.
spec/splash-dflash-50tps-100cache/implementation_notes.md:29:- T3b0 row-budget probe, 2026-10-31 16:56: directly launched the same guarded control binary and model, this time with `--verify-rows 1`, on “Briefly explain why the sky is blue.” Server returned 32 greedy tokens; the trace has 32 token IDs, 31 request cycles and `verified: 1` on each, with 11 additional warmup cycles. `analyze_native_trace.rb` compared all IDs with the T3a `--verify-rows all` run and reported exact match; row-1 interval was 2163.895 ms / 14.326 token/s. This is one short speculative-versus-speculative comparison: DFlash still ran, so it is not a target-alone reference. The startup log incorrectly printed `--verify-rows auto`; the per-cycle trace is the evidence of actual one-row verification. System swap used rose 2075.12→2178.94 MiB (+103.82 MiB); cause is unknown, zero-swap acceptance fails, and no row-1 physical-footprint peak was captured. Raw traces, response, log, and limitations are in `evidence/t3b-row1/`. Follow-on audit found existing `target_sampling_metal_test.mm` has broad sampled tests but the main speculative exactness and whole-vocabulary fixtures use q=1 for the proposed token; add an explicit non-one-hot q acceptance/residual case and sabotage the production Metal kernels before claiming coverage. Luna's proposed fixture uses p=(.1,.2,.3,.4), q=(.4,.6) on candidates 0/1, accepts token 0, rejects token 1, and must correct to token 3; exact coordinates and build command remain to validate in T3b2.
spec/splash-dflash-50tps-100cache/implementation_notes.md:34:- T3b2 sampled-kernel test committed in Splash as `ba3bd14` (`spec/splash-dflash-50tps-100cache: T3b2 sampled verifier test`), one test file only. It exercises `Sampling::addVerify` plus `Sampling::addAcceptance` against the production metallib. Per-row q=(.4,.6) and target p=(.1,.2,.3,.4): row 0 accepts token 0 (`.2*.4 < .1`), row 1 rejects token 1 (`.5*.6 >= .2`); correction uniforms 0, .4, .45 must select 2, 2, 3. This independently tests zero residual-prefix skipping, residual scale, and subtracting both q masses. A second binary p=.25/q=.5 test rejects exact equality under the production strict `<` operator and accepts at uniform .4999. `kept_weight` bounds-checks `token >= vocabulary` before reading logits, so zero-q UINT32_MAX candidate sentinels do not index outside the vocabulary. Gemini initially misread the per-row q initialization and incorrectly objected that q0 was from row 0 only; after the loop was provided it corrected that critique. Gemini also initially recommended acceptance at equality based on continuous uniforms, then accepted that finite PRNG values and the existing `<` implementation make strict rejection the pinned local contract. Its suggestion to test correction uniform 0 was added.
spec/splash-dflash-50tps-100cache/implementation_notes.md:37:- T3b3 statistical test completed in Splash commit `3a037c7`. Production Metal `addInitial` vs `addVerify`/`addAcceptance` passed 16,384-sample fixed-seed checks for row 0 and forced-accepted row 1 using p=(.125,.125,.25,.5), q=(.75,.25); all six chi-square values were below 16.27. Three fail-first shader faults (candidate-q lookup, acceptance threshold, residual subtraction) each failed at the new Monte Carlo stage; clean shader/test rerun passed in 33.76 s. Evidence: `evidence/t3b3-sampled-distribution.md`. This remains synthetic-kernel coverage, not Runtime wiring or real-model sampling.
spec/splash-dflash-50tps-100cache/implementation_notes.md:46:  3. By coupling the DFlash2 draft model with the lookahead prefetcher, the engine knows upcoming candidate tokens $K \ge 3$ steps ahead *before* the target model verifies them, transforming the idealized simulation into live reality.
spec/splash-dflash-50tps-100cache/implementation_notes.md:68:- **Sabotage Verification:** Disabled recency protection. Hit rate collapsed to 96.14% (12,989 late misses, 36,310 cold misses, -3.73% drop), proving recency protection is essential to prevent speculative lookahead candidates from evicting hot working sets.
spec/splash-dflash-50tps-100cache/implementation_notes.md:74:- **Fail-First Sabotage Test:** Injected forced candidate acceptance on mismatch; detected 24 divergences with fail-first error caught at token #15 (`expected 20802, got 19148`).
spec/splash-dflash-50tps-100cache/implementation_notes.md:97:  1. **Premature Read-Ahead Halting:** `ExpertStore::Impl::load()` unconditionally called `readers->halt(*ahead.batch)` at line 1836, killing in-flight candidate reads before they had time to complete. Changed to `if (ahead.batch && ahead.block != index) readers->halt(*ahead.batch);` so the active block's prefetch continues reading in the background.
spec/splash-dflash-50tps-100cache/implementation_notes.md:103:  - Useful candidate prefetch reached **8.9 to 13.6 GB** per coding workload without host swap growth.
spec/splash-dflash-50tps-100cache/implementation_notes.md:118:  - macOS XNU does not support Linux-style `O_DIRECT`; Splash's `fcntl(fd, F_NOCACHE, 1)` with `pread` is the correct path.
spec/splash-dflash-50tps-100cache/implementation_notes.md:139:- Predictor admission with the identity-bound `candidates-iq2xs-rank8-rw10-serving-v2` checkpoint preserved both 256-token baseline token traces, but measured 12.111 greedy / 12.852 sampled tok/s. Its combined decode compute-ready hit rate was 81.57% (308,458 / 378,148); decode reads were 143.61 GB, including 88.82 GB demand reads. The no-predictor full2 pair read 116.59 GB, including 72.29 GB demand. Predictor admission published 17,664 candidate groups and marked 52,272 groups late. `predictor_late` is not a proven demand-fallback count: late reads can remain in staging and be consumed later.
spec/splash-dflash-50tps-100cache/implementation_notes.md:145:- `verify-rows auto` remains rejected as a candidate: the first greedy trace differed from full2 at token 108, and a repeated auto greedy trace differed from the first at token 34. These divergent traces cannot serve as a valid speedup arm until T3b1's target-only greedy reference resolves which behavior is correct.
spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md:3:Date: 2026-11-02 local. This was a storage-only diagnostic: no model process or GPU was loaded. The test used the two existing IQ3_S GGUF shards on internal `disk0` (APFS, Apple SSD AP0512Z), opened read-only with macOS `F_NOCACHE`. The harness issues deterministic, nonrepeating 1 MiB aligned `pread` extents at a coprime-stride permutation across the combined shards. It measures bytes divided by monotonic elapsed time. This approximates random expert-source reads; it does not replay exact layer/expert extents or include Metal staging/repack.
spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md:18:The physical device sustains about 3.35 GB/s on this synthetic 1 MiB no-cache random-read stream. This exceeds the prior model-window observation of about 2.65 GB/s, so some device bandwidth is unused in the full decode path, but the measured headroom is only about 26%, nowhere near the multi-fold increase needed to avoid reducing expert-source bytes. At 3.35 GB/s, 50 output tokens/s permits at most 67 MB/output if every source byte reaches storage. The separate paired route trace reports 206 MB/output of native non-spec source extents; the separate T7.3e service trace reports 297 MB/output of ExpertStore demand counters. Those are different captures and byte scopes, so the implied 67.5% and 77.4% reductions are conditional budgets, not proof of physical per-request traffic.
spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md:20:This screen rejects a simple increase from 32 to 64 global pread workers as a likely 4–5× throughput route. It does not reject asynchronous Metal I/O or earlier demand hiding, and it does not establish an exact production read ceiling. The next runtime work must reduce source bytes or prevent them from landing on the critical path; minor concurrency tuning cannot satisfy the 50 tok/s budget.
spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/cache-replay.json:16:      "expert_arena_bytes": 8669642752
spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/cache-replay.json:52:      "expert_arena_bytes": 25807308649

exec
/bin/zsh -lc "rg -n 'class ExpertStore|ExpertStore::|prefetch|select.*victim|evict|verifyRows|verify_rows' /private/tmp/splash-s2-integrated --glob '*.{cpp,h,mm}' -m 4" in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
/private/tmp/splash-s2-integrated/dev/benchmarks/teacher_logits.mm:292:      context.verifyRows = model::VerifyRows::All;
/private/tmp/splash-s2-integrated/dev/benchmarks/backend_benchmark.mm:393:// memory pressure the engine evicts the cached prefixes the checks reuse.
/private/tmp/splash-s2-integrated/dev/benchmarks/backend_benchmark.mm:482:// One reclaim pass evicts every unpinned entry and releases the extents it
/private/tmp/splash-s2-integrated/dev/benchmarks/backend_benchmark.mm:484:void evictAllCache(engine::Cache &resources) {
/private/tmp/splash-s2-integrated/dev/benchmarks/backend_benchmark.mm:485:  static_cast<void>(resources.evictAll());
/private/tmp/splash-s2-integrated/dev/benchmarks/decode_profile.mm:581:              .prefetchBytes = delta(use.prefetchReadBytes, oldUse.prefetchReadBytes),
/private/tmp/splash-s2-integrated/dev/benchmarks/decode_profile.mm:586:                      "prefetch_bytes=%llu useful_prefetch_bytes=%llu unused_prefetch_bytes=%llu "
/private/tmp/splash-s2-integrated/dev/benchmarks/decode_profile.mm:593:                      static_cast<unsigned long long>(readAccounting.prefetchBytes),
/private/tmp/splash-s2-integrated/runtime/main.mm:214:  config.resources.verifyRows = arguments.verifyRows;
/private/tmp/splash-s2-integrated/runtime/engine/StateCache.cpp:226:  return erase(checkpoint.kvBlock, true).evicted;
/private/tmp/splash-s2-integrated/runtime/engine/StateCache.cpp:363:    throw std::logic_error("state eviction candidate became pinned");
/private/tmp/splash-s2-integrated/runtime/engine/StateCache.cpp:388:void StateCache::evict(uint64_t kvBlock) noexcept {
/private/tmp/splash-s2-integrated/runtime/engine/StateCache.cpp:419:  evict(kvBlock);
/private/tmp/splash-s2-integrated/runtime/engine/MemoryGovernor.cpp:313:  // Only the system's critical signal warrants dropping every evictable cache
/private/tmp/splash-s2-integrated/runtime/engine/MemoryGovernor.cpp:384:  // Every critical pass evicts everything again by itself.
/private/tmp/splash-s2-integrated/dev/tools/expert_predictor_train.cpp:48:  uint32_t verifyRows = 0;
/private/tmp/splash-s2-integrated/dev/tools/expert_predictor_train.cpp:61:  uint32_t verifyRows = 0;
/private/tmp/splash-s2-integrated/dev/tools/expert_predictor_train.cpp:154:  descriptor.verifyRows = read16(header, 26);
/private/tmp/splash-s2-integrated/dev/tools/expert_predictor_train.cpp:160:      descriptor.topK == 0 || descriptor.topK > descriptor.experts || descriptor.verifyRows != 8 ||
/private/tmp/splash-s2-integrated/runtime/engine/Engine.cpp:2085:// has come back. The KV it evicts before then frees pages other KV may
/private/tmp/splash-s2-integrated/runtime/engine/Engine.cpp:2091:// the pressure controller owns that shrink, and evicting for an allocator
/private/tmp/splash-s2-integrated/runtime/engine/Engine.cpp:2099:  if (reclaimed.madeProgress || reclaimed.evictedKv)
/private/tmp/splash-s2-integrated/runtime/engine/Engine.cpp:2132:// evicting the state returns its cell and context window to the pool the
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:362:    uint32_t verifyRows = 0;
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:420:  // when it evicts the state or writes it to disk. Held rows and the
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:441:  VerifyRows verifyRowsConfig = VerifyRows::Auto;
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:472:        targetOnlyGreedy(value.targetOnlyGreedy), verifyRowsConfig(value.verifyRows) {
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_cache_test.cpp:253:          "scheduling probe refreshed the oldest state's eviction order");
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_cache_test.cpp:301:            "KV eviction fixture did not evict the cached tail");
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_cache_test.cpp:308:            "a refresh kept an evicted block or re-hashed the blocks that stayed");
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_cache_test.cpp:363:          "state eviction fixture did not remove the deepest state");
/private/tmp/splash-s2-integrated/runtime/engine/Bootstrap.mm:405:        // and one empty KV extent. No cache data is evicted.
/private/tmp/splash-s2-integrated/runtime/metal/abi/Sampling.h:183:// rows, draft_verify_rows), chosen for the whole batch by expected accepted
/private/tmp/splash-s2-integrated/runtime/ops/Sampling.cpp:381:  requireBytes(buffers.verifyRows, lanes * sizeof(uint32_t), "verify rows");
/private/tmp/splash-s2-integrated/runtime/ops/Sampling.cpp:398:             buffers.acceptedCounts, buffers.verifyRows},
/private/tmp/splash-s2-integrated/runtime/ops/DraftSelector.cpp:96:                                  const metal::MetalBuffer &verifyRows, const VerifyRowsModel &model,
/private/tmp/splash-s2-integrated/runtime/ops/DraftSelector.cpp:127:  requireBytes(verifyRows, uint64_t{lanes} * sizeof(uint32_t), "verify rows");
/private/tmp/splash-s2-integrated/runtime/ops/DraftSelector.cpp:128:  graph.add("draft_verify_rows", {confidence, verifyRows}, params, {1, 1, 1}, {1, 1, 1});
/private/tmp/splash-s2-integrated/runtime/engine/Status.cpp:128:// and prefetches, and whether a failure poisoned it.
/private/tmp/splash-s2-integrated/runtime/engine/Status.cpp:136:      << ",\"cached_rows\":" << table->cachedRows << ",\"evictions\":" << table->evictions;
/private/tmp/splash-s2-integrated/runtime/engine/Status.cpp:151:  out << ",\"prefetch_requested_rows\":" << table->prefetchRequestedRows
/private/tmp/splash-s2-integrated/runtime/engine/Status.cpp:152:      << ",\"prefetch_read_rows\":" << table->prefetchReadRows
/private/tmp/splash-s2-integrated/runtime/engine/KvCache.cpp:663:KvCache::evictionCandidate(uint64_t after) const {
/private/tmp/splash-s2-integrated/runtime/engine/KvCache.cpp:702:    throw std::logic_error("cannot evict a referenced KV cache block");
/private/tmp/splash-s2-integrated/runtime/engine/Cache.cpp:556:CacheReclaimResult Cache::evictAll() {
/private/tmp/splash-s2-integrated/runtime/engine/Cache.cpp:558:  bool evicted = false;
/private/tmp/splash-s2-integrated/runtime/engine/Cache.cpp:560:  while (evictOne({.mode = CacheReclaimMode::KeepExtents, .upTo = ReclaimClass::InUse}).madeProgress)
/private/tmp/splash-s2-integrated/runtime/engine/Cache.cpp:561:    evicted = true;
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_test.cpp:381:  static_cast<void>(cache.evictAll());
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_test.cpp:387:          "evicted shared publication stranded its waiter");
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_test.cpp:674:  // plans a junction; that conversation's checkpoint at 4096 is evicted.
/private/tmp/splash-s2-integrated/dev/tests/engine/engine_test.cpp:681:          "the other conversation's checkpoint was not evicted");
/private/tmp/splash-s2-integrated/runtime/engine/NativeArguments.cpp:124:    result.verifyRows = parseVerifyRows(rows, "SPLASH_VERIFY_ROWS");
/private/tmp/splash-s2-integrated/runtime/engine/NativeArguments.cpp:199:      result.verifyRows = parseVerifyRows(value, "--verify-rows");
/private/tmp/splash-s2-integrated/runtime/engine/RuntimeResources.mm:592:    model::VerifyRows verifyRows, bool targetOnlyGreedy)
/private/tmp/splash-s2-integrated/runtime/engine/RuntimeResources.mm:604:      aneFfnOutcome_(std::move(aneFfnOutcome)), spillAlways_(spillAlways), verifyRows_(verifyRows),
/private/tmp/splash-s2-integrated/runtime/engine/RuntimeResources.mm:975:  reportVerifyRows(loaded, config.verifyRows);
/private/tmp/splash-s2-integrated/runtime/engine/RuntimeResources.mm:1169:        std::move(historyStream), config.kvSpillAlways, config.verifyRows,
/private/tmp/splash-s2-integrated/dev/tests/engine/kv_page_cache_test.cpp:149:  rejects([&] { cache.erase(root.id); }, "cannot evict a referenced KV cache block",
/private/tmp/splash-s2-integrated/dev/tests/engine/kv_page_cache_test.cpp:150:          "parent block was evicted before children");
/private/tmp/splash-s2-integrated/dev/tests/engine/kv_page_cache_test.cpp:152:  require(cache.evictionCandidate(0).value().id == right.id &&
/private/tmp/splash-s2-integrated/dev/tests/engine/kv_page_cache_test.cpp:153:              cache.evictionCandidate(right.id).value().id == other.id &&
/private/tmp/splash-s2-integrated/runtime/model/Qwen4Steps.cpp:289:  if (!ahead_.empty()) weights_.streamedTable->prefetch(ahead_);
/private/tmp/splash-s2-integrated/dev/tests/engine/sparse_row_store_test.cpp:6:// and reads a prefetch's rows ahead, below stages, within its bound,
/private/tmp/splash-s2-integrated/dev/tests/engine/sparse_row_store_test.cpp:7:// skipping rows an earlier prefetch still reads and dropping a row it fails
/private/tmp/splash-s2-integrated/dev/tests/engine/sparse_row_store_test.cpp:8:// to read; and a store that goes while a prefetch reads waits for it.
/private/tmp/splash-s2-integrated/dev/tests/engine/sparse_row_store_test.cpp:98:uint64_t bytesFor(uint64_t rows, uint32_t prefetchRows) {
/private/tmp/splash-s2-integrated/runtime/ops/MoE.cpp:280:                          std::span<const uint32_t> verifyRows,
/private/tmp/splash-s2-integrated/runtime/ops/MoE.cpp:291:    record.verifyRows = verifyRows;
/private/tmp/splash-s2-integrated/runtime/ops/MoE.cpp:319:  if (buffers.verifyRows) {
/private/tmp/splash-s2-integrated/runtime/ops/MoE.cpp:323:    requireBytes(buffers.verifyRows, uint64_t{rows / SPLASH_TARGET_VERIFY_ROWS} * sizeof(uint32_t),
/private/tmp/splash-s2-integrated/dev/tests/engine/verify_budget_test.cpp:124:    lane.verifyRows = random() % 4 ? 8 : 1 + static_cast<uint32_t>(random() % 8);
/private/tmp/splash-s2-integrated/dev/tests/engine/verify_budget_test.cpp:159:  lane.verifyRows = 8;
/private/tmp/splash-s2-integrated/dev/tests/engine/verify_budget_test.cpp:171:  const auto laneOf = [](uint32_t verifyRows, uint32_t accepted, bool labels) {
/private/tmp/splash-s2-integrated/dev/tests/engine/verify_budget_test.cpp:175:    lane.verifyRows = verifyRows;
/private/tmp/splash-s2-integrated/runtime/model/ModelSizing.cpp:50:      result.tableFloorBytes = SparseRowStore::workingBytes(image.streamedRows->rowBytes, rows.prefetchRows,
/private/tmp/splash-s2-integrated/runtime/model/ModelSizing.cpp:60:    result.expertFloorBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
/private/tmp/splash-s2-integrated/runtime/model/Qwen4ExpTarget.cpp:374:                  {b.normalized, h.zeros, h.branch, b.moe, b.verifyRows, step.traceRows}, layer.ffn, *step.moe);
/private/tmp/splash-s2-integrated/runtime/model/Qwen4ExpTarget.cpp:464:  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
/private/tmp/splash-s2-integrated/dev/tests/engine/draft_selector_metal_test.mm:11:// draft_verify_rows must choose the verify rows whose expected tokens per
/private/tmp/splash-s2-integrated/dev/tests/engine/draft_selector_metal_test.mm:345:// draft_verify_rows against every assignment of 1 to maximum rows per lane:
/private/tmp/splash-s2-integrated/dev/tests/engine/draft_selector_metal_test.mm:350:void verifyRowsChoice(MetalBackend &backend) {
/private/tmp/splash-s2-integrated/dev/tests/engine/draft_selector_metal_test.mm:353:  MetalBuffer verifyRows = allocate(backend, kLanes * sizeof(uint32_t));
/private/tmp/splash-s2-integrated/dev/tests/engine/slot_recycler_test.cpp:110:          "LRU did not evict the globally oldest key");
/private/tmp/splash-s2-integrated/dev/tests/engine/slot_recycler_test.cpp:161:  require(slots.find(2) == held, "freeing an LRU slot evicted another key");
/private/tmp/splash-s2-integrated/dev/tests/engine/slot_recycler_test.cpp:259:  // One free slot and one occupied evictable slot are both usable. A slot
/private/tmp/splash-s2-integrated/dev/tests/engine/slot_recycler_test.cpp:261:  require(slots.availableSlots(7) == 2, "available count omitted free/evictable slots or included protected slots");
/private/tmp/splash-s2-integrated/runtime/model/SparseRowStore.cpp:62:// The distinct ids of a stage or a prefetch, each with the order it came
/private/tmp/splash-s2-integrated/runtime/model/SparseRowStore.cpp:112:uint64_t SparseRowStore::workingBytes(uint32_t rowBytes, uint32_t prefetchRows, uint32_t stageRows) noexcept {
/private/tmp/splash-s2-integrated/runtime/model/SparseRowStore.cpp:113:  // A prefetched row's bytes, id and destination; a stage's dedupe map (three
/private/tmp/splash-s2-integrated/runtime/model/SparseRowStore.cpp:116:  const uint64_t prefetch = uint64_t{prefetchRows} * (uint64_t{rowBytes} + sizeof(uint32_t) + sizeof(uint8_t *));
/private/tmp/splash-s2-integrated/dev/tests/engine/paged_attention_plan_test.mm:981:  const uint64_t queryWidth = uint64_t{group} * dimension, verifyRows = uint64_t{lanes} * kv::kVerifyRows;
/private/tmp/splash-s2-integrated/dev/tests/engine/paged_attention_plan_test.mm:1000:  const uint64_t rows = std::max<uint64_t>(tokens, verifyRows);
/private/tmp/splash-s2-integrated/dev/tests/engine/paged_attention_plan_test.mm:1034:                       Extents{{0, verifyRows * packedWidth * 2, 2, "attention q/k/v"},
/private/tmp/splash-s2-integrated/dev/tests/engine/paged_attention_plan_test.mm:1035:                               {1, verifyRows * 32 * 4, 4, "attention RoPE cosine"},
/private/tmp/splash-s2-integrated/dev/tests/engine/memory_governor_test.cpp:302:  // only the OS critical verdict drops every evictable entry.
/private/tmp/splash-s2-integrated/dev/tests/engine/memory_governor_test.cpp:399:// evicts everything.
/private/tmp/splash-s2-integrated/dev/tests/engine/memory_governor_test.cpp:428:  // nothing waits for then evicts nothing; one a request waits for frees
/private/tmp/splash-s2-integrated/dev/tests/engine/memory_governor_test.cpp:527:// measurement replaces it, and every critical pass evicts everything afresh.
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_candidate_rollback_contract_test.cpp:22:      [&] { calls.emplace_back("evicted-undo"); },
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_candidate_rollback_contract_test.cpp:35:      [&] { calls.emplace_back("mapped-undo"); }, [&] { calls.emplace_back("evicted-undo"); },
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_candidate_rollback_contract_test.cpp:37:  require(calls == std::vector<std::string>{"local", "evicted-undo", "free"},
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_candidate_rollback_contract_test.cpp:38:          "unmapped claimed slot did not restore eviction then free slot");
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_store_test.mm:172:  return {.memoryBytes = arena + ExpertStore::fixedBytes(blocks, shape),
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_store_test.mm:275:    // two blocks taking turns, so each block's load evicts the other's
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_store_test.mm:383:    decodePrefetched += decode.prefetched;
/private/tmp/splash-s2-integrated/dev/tests/engine/expert_store_test.mm:385:      return use.readBytes == use.demandReadBytes + use.prefetchReadBytes &&
/private/tmp/splash-s2-integrated/dev/tests/engine/native_engine_loop_test.cpp:1547:  require(paced.stateCache.entries == 1 && paced.stateCache.evictions == 1 &&
/private/tmp/splash-s2-integrated/dev/tests/engine/native_engine_loop_test.cpp:1549:          "host pressure did not evict toward its target, keeping the resume "
/private/tmp/splash-s2-integrated/dev/tests/engine/native_engine_loop_test.cpp:1553:  // pass that nothing waits for evicts nothing there: the state a third
/private/tmp/splash-s2-integrated/dev/tests/engine/native_engine_loop_test.cpp:1565:          "a pass that nothing waited for evicted past the warning margin");
/private/tmp/splash-s2-integrated/dev/tests/engine/gguf_moe_test.mm:1151:// (MoeBuffers::verifyRows). With every row verified, its output and tile kinds
/private/tmp/splash-s2-integrated/dev/tests/engine/gguf_moe_test.mm:1189:    const auto run = [&](const MetalBuffer &verifyRows) {
/private/tmp/splash-s2-integrated/dev/tests/engine/gguf_moe_test.mm:1192:      b.moe.verifyRows = verifyRows;
/private/tmp/splash-s2-integrated/dev/tests/engine/moe_prefetch_interface_contract_test.cpp:7:// A streamed implementation that covers routing/load but omits prefetch must
/private/tmp/splash-s2-integrated/runtime/model/RuntimeArenas.cpp:302:    put(DecodeTensor::Locations, bytesFor<uint32_t>(uint64_t{shape->verifyRows} * (shape->selectedBlocks + 1)));
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:103:                        std::span<const uint32_t> verifyRows,
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:112:           << ",\"verify_rows\":[";
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:113:    for (size_t i = 0; i < verifyRows.size(); ++i) {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:115:      fields << verifyRows[i];
/private/tmp/splash-s2-integrated/runtime/model/ModelDescriptor.mm:853:                       .verifyRows = ExecutionLimits::targetVerifyRows,
/private/tmp/splash-s2-integrated/dev/tests/engine/target_sampling_metal_test.mm:994:             {&AcceptanceBuffers::verifyRows, lanes * 4, 4, "verify rows"}})
/private/tmp/splash-s2-integrated/dev/tests/engine/dflash_batch_control_metal_test.mm:65:              const std::array<uint32_t, kLanes> &verifyRowsReference = kAllRows,
/private/tmp/splash-s2-integrated/dev/tests/engine/dflash_batch_control_metal_test.mm:89:  MetalBuffer verifyRows =
/private/tmp/splash-s2-integrated/dev/tests/engine/dflash_batch_control_metal_test.mm:91:  std::copy(verifyRowsReference.begin(), verifyRowsReference.end(),
/private/tmp/splash-s2-integrated/dev/tests/engine/dflash_batch_control_metal_test.mm:92:            contents<uint32_t>(verifyRows));
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:159:void SlotRecycler::evict(uint32_t slot, bool ghost) {
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:160:  if (leaseCount_[slot] != 0) throw std::logic_error("cannot evict a leased slot");
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:174:  evict(slot, true);
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:251:      evict(slot, false);
/private/tmp/splash-s2-integrated/dev/tests/engine/prefill_profile_options_test.cpp:46:                                         .prefetchBytes = 60,
/private/tmp/splash-s2-integrated/dev/tests/engine/prefill_profile_options_test.cpp:52:                                           .prefetchBytes = 60,
/private/tmp/splash-s2-integrated/dev/tests/engine/prefill_profile_options_test.cpp:55:    }, "prefill expert reads do not equal demand plus prefetch bytes");
/private/tmp/splash-s2-integrated/dev/tests/engine/prefill_profile_options_test.cpp:59:                                           .prefetchBytes = 60,
/private/tmp/splash-s2-integrated/dev/tests/engine/moe_trace_test.mm:84:    record.verifyRows = partial ? std::span<const uint32_t>(verify) : std::span<const uint32_t>{};
/private/tmp/splash-s2-integrated/dev/tests/engine/moe_trace_test.mm:99:  std::array<uint32_t, 1> verifyRows{5};
/private/tmp/splash-s2-integrated/dev/tests/engine/moe_trace_test.mm:121:    record.verifyRows = verifyRows;
/private/tmp/splash-s2-integrated/dev/tests/engine/moe_trace_test.mm:242:              [prediction[@"verify_rows"][0] unsignedIntValue] == 5 &&
/private/tmp/splash-s2-integrated/runtime/model/ModelFactory.cpp:110:          // a step stages and prefetches from the family.
/private/tmp/splash-s2-integrated/dev/tests/engine/native_arguments_test.cpp:157:      {"verify_rows_all", [](NativeArguments &read) { read.verifyRows = model::VerifyRows::All; }},
/private/tmp/splash-s2-integrated/dev/tests/engine/native_arguments_test.cpp:159:      {"verify_rows_auto", [](NativeArguments &) {}},
/private/tmp/splash-s2-integrated/dev/tests/engine/native_arguments_test.cpp:207:           read.verifyRows == meant.verifyRows && read.targetOnlyGreedy == meant.targetOnlyGreedy;
/private/tmp/splash-s2-integrated/dev/tests/engine/native_arguments_test.cpp:240:  require(parse(model, {"auto", "auto"}).verifyRows == model::VerifyRows::Auto &&
/private/tmp/splash-s2-integrated/dev/tests/engine/model_runtime_oracle_test.mm:1482:                          model::VerifyRows verifyRows,
/private/tmp/splash-s2-integrated/dev/tests/engine/model_runtime_oracle_test.mm:1485:  model::RuntimeInstrumentation::setVerifyRows(executor, verifyRows);
/private/tmp/splash-s2-integrated/dev/tests/engine/model_runtime_oracle_test.mm:4161:// older entry and the newer, which the telemetry counts as evictions, and a
/private/tmp/splash-s2-integrated/dev/tests/engine/model_runtime_oracle_test.mm:4754:            << " mean_verify_rows=" << double(verifiedRows) / double(laneCycles) << '\n';
/private/tmp/splash-s2-integrated/runtime/model/VerifyBudget.cpp:171:    if (!lane.verifyRows || lane.verifyRows > kBlockRows || lane.accepted > kPositions)
/private/tmp/splash-s2-integrated/runtime/model/VerifyBudget.cpp:173:    rows += lane.verifyRows;
/private/tmp/splash-s2-integrated/runtime/model/VerifyBudget.cpp:194:    const uint32_t last = std::min({lane.accepted, lane.verifyRows - 1, kPositions - 1});
/private/tmp/splash-s2-integrated/dev/tests/engine/runtime_status_test.cpp:312:                    "\"embedding_evictions\":9,\"arena_bytes\":5,\"cached_bytes\":6,"
/private/tmp/splash-s2-integrated/dev/tests/engine/runtime_status_test.cpp:337:  require(json.find("\"verify_rows\":\"auto\",\"verify_rows_adaptive\":true,"
/private/tmp/splash-s2-integrated/dev/tests/engine/runtime_status_test.cpp:338:                    "\"physical_target_verify_rows\":8") != std::string::npos &&
/private/tmp/splash-s2-integrated/dev/tests/engine/runtime_status_test.cpp:339:              unmeasured.find("\"verify_rows\":\"auto\",\"verify_rows_adaptive\":false,"
/private/tmp/splash-s2-integrated/dev/tests/engine/runtime_resources_test.mm:407:  moe.verifyRows = model::VerifyRows::All;
/private/tmp/splash-s2-integrated/runtime/metal/kernels/common/gguf_staged_tile.h:63:// dequantized from, so the prefetch holds no second meta unit.
/private/tmp/splash-s2-integrated/runtime/model/QwenTarget.cpp:442:                {b.normalized, std::move(residual), std::move(output), b.moe, b.verifyRows, step.traceRows}, ffn,

exec
/bin/zsh -lc "rg -n '("'^| )([A-Za-z_:~]+::)?(load|prefetch|claim|acquire|victim|select|read|choose|plan|stage|submit)[A-Za-z_]*'"\\(' /private/tmp/splash-s2-integrated/runtime/model/{ExpertStore.cpp,SlotRecycler.cpp,Runtime.cpp,VerifyBudget.cpp} | head -90" in /Users/zayaantaha/coding/kaplumba
 succeeded in 0ms:
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:196:SlotRecycler::Lease SlotRecycler::acquireLease(uint32_t slot) {
/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:232:uint32_t SlotRecycler::claim(uint64_t key, uint64_t load, bool chunk) {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:521:      : backend(backend), shape(shape), geometry(std::move(geometry)), readers(std::move(readers)),
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:522:        replacementPolicy(replacementPolicy), readAheadPolicy(readAheadPolicy), executionMode(executionMode),
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:539:  void load(uint32_t block, ops::MoePhase phase, uint32_t rows, bool predicted, std::span<const PartTiles> parts,
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:585:  void readPiece(const Group &group, const Piece &piece, bool speculative) const;
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:586:  void stage(uint32_t block, uint32_t capacity, ExpertStoreStats::Use &use);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:588:  void planAhead(uint32_t block, std::span<const uint32_t> experts, ExpertStoreStats::Use &use,
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:590:  [[nodiscard]] bool planCandidateAdmissions(uint32_t demandBlock, ExpertStoreStats::Use &use);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:594:  void readBlockAhead(uint32_t block, ops::MoePhase phase);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1068:void ExpertStore::Impl::readPiece(const Group &group, const Piece &piece, bool speculative) const {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1087:      readRepackRows(blocks[group.block].experts.projections[piece.z],
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1118:void ExpertStore::Impl::stage(uint32_t index, uint32_t capacity, ExpertStoreStats::Use &use) {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1146:      while (routed && reading(rest)) std::this_thread::yield();
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1193:    readPiece(now.groups[piece.group], piece, false);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1254:bool ExpertStore::Impl::planCandidateAdmissions(uint32_t demandBlock, ExpertStoreStats::Use &use) {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1285:      ExpertCandidateSelector::select(activeRows, resident, inFlight, expertBytes, budget);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1300:  planAhead(demandBlock, selected, use, true, true);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1378:                  // claim() already evicted this slot in SlotRecycler. Mirror
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1558:void ExpertStore::Impl::planAhead(uint32_t index, std::span<const uint32_t> experts, ExpertStoreStats::Use &use,
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1636:          readPiece(ahead.reads.groups[piece.group], piece, true);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1776:      readers->run(now.pieces.size(), [&](size_t task) { readPiece(group, now.pieces[task], false); });
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1811:void ExpertStore::Impl::load(uint32_t index, ops::MoePhase phase, uint32_t rows, bool predicted,
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1904:    // Stop unstarted guesses. stage() waits for the pieces of routed experts
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1907:    stage(index, roundPlaces(phase, routable(rows)), use);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1929:      planAhead(index, waitingExperts, use);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1956:          planAhead(nextBlock, experts, use, true, candidateAdmissionEnabled);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1975:void ExpertStore::Impl::readBlockAhead(uint32_t index, ops::MoePhase phase) {
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1983:  planAhead(index, experts, counters.uses[static_cast<size_t>(phase)], true);
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:2228:        ops::QuantizedSegment::planes(projection.format, static_cast<uint32_t>(size.slots * projection.rows),
/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:2229:                                      static_cast<uint32_t>(projection.columns), plane(0), plane(1), plane(2));
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:87:      : completion_(std::move(completion)), reads_(std::move(reads)), ticket_(std::move(ticket)),
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:90:  bool ready() const noexcept override { return ticket_.ready(); }
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:459:                                       StreamedParts::loaded(value.model, value.blockCache != nullptr))),
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:881:  static void stageSamplingCycle(Request &entry) noexcept {
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:928:  static bool readsSpilledKv(const ModelBatchItem &item) noexcept {
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:975:        (plan.passes > 1 && (items.size() != 1 || readsSpilledKv(items.front()))))
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:1457:  submitInitialSelection(std::span<const ModelBatchItem> items,
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2626:          items_(items.begin(), items.end()), reads_(std::move(reads)),
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2628:      submit(draft);
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2667:        submit(target);
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2708:          submit(commit);
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2736:    bool ready() const noexcept override {
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2776:    void submit(const CommandGraph &graph) {
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2824:        planDraftContext(0, static_cast<uint32_t>(request.prompt.size()), {}));
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:2987:Runtime::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:3288:      Impl::stageSamplingCycle(entry);
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:3771:    setDraftContextPlan(id, planDraftContext(prefixTokens, promptTokens, {}));
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:3871:ModelMemoryPlan plannedRuntimeMemory(const LoadedModel &model,
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:3878:          plannedPrefillBytes(geometry, operators),
/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:3879:          plannedDecodeBytes(geometry, operators)};

codex
# Splash IQ3_S decode strategy review

**The evidence does not prove that 50 tok/s is impossible for every exact implementation on this machine. It does show that the current read volume and measured storage rate cannot support it, and that prefetch alone cannot close the gap.** The best measured candidate is approximately **11.49 tok/s median** on a short greedy workload; it is not yet an accepted ≥1,000-token greedy and sampled operating point.

The highest-value next step is a **causal, byte-weighted replay of the existing paired trace**. It should determine whether information available before an eviction or read can materially reduce total source bytes at the existing cache budget. Only then should a retention or admission policy go into the runtime.

## 1. Bound and scope check

For 128 output tokens at 50 tok/s, the decode window is **2.56 s**. At **3.35 GB/s**, the storage budget is:

\[
2.56 \times 3.35 = 8.576\ \text{GB},\quad 67.0\ \text{MB/output}.
\]

The brief’s arithmetic is correct, subject to the scopes below:

| Comparison | Bytes / 128 outputs | Required reduction to 8.576 GB |
|---|---:|---:|
| Isolated-cache **demand source** reads | 24.28–24.32 GB | **64.7–64.8%** |
| Separate whole-device decode window | 30.693 GB | **72.1%** |
| Separate high-cache **demand source** reads | 38.073 GB | **77.5%** |
| Same high-cache request, demand **plus prefetch** | 42.242 GB | **79.7%** |

At 5 GB/s, the budget is 12.8 GB, or **47.3% less** than 24.3 GB. All of these use decimal GB; the cache and RAM capacities quoted in GiB or MiB must not be mixed into those calculations.

**The important scope correction:** the 24.3 GB is demand-only *source-read accounting*. Prefetch also consumes storage bandwidth. The actual condition is on **total physical reads**, including useful and unused prefetch, read amplification, and other traffic during decode. Nor can the 24.3 GB demand counter and the 30.693 GB device window be added or treated as measurements of the same request: they came from separate captures with different instrumentation and workload setup. The device counter is system-wide; its small idle baseline does not rule out model-induced swap or other pressure-related I/O. See the [isolated/shared comparison](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md) and [device-read budget](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3aa-physical-read-budget-20261102/report.md).

The **17.9 tok/s** figure follows from 24.3 / 3.35 = **7.25 s**, then 128 / 7.25 = **17.6 tok/s**; using 24.0 GB gives the brief’s **17.9 tok/s**. This is a conditional steady-state I/O bound if those source bytes all become physical reads and 3.35 GB/s applies to the actual access stream. Perfect overlap does not remove the total-byte requirement, although a finite measurement can benefit from work done before its decode window.

The 3.35 GB/s measurement is **not a proven ceiling for production expert reads**: it used aligned, nonrepeating **1 MiB** no-cache random `pread` extents, not the actual expert extent-size, alignment, staging, and scheduling distribution. It plateaued near 3.35 GB/s at 8–64 workers, so more workers alone look weak, but an extent-replay measurement is needed. [Storage screen](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md).

The **48.44 tok/s** zero-host-gap figure is also a counterfactual for one trace, not a universal compute ceiling. At its observed yield, 50 tok/s requires **47.41 ms/cycle**, versus **48.93 ms/cycle** after subtracting measured host gaps: about **3.1% less residual time** is still needed. Different verification yield, scheduling, or kernels could change it. The gaps are not all proven SSD service. [Cycle reconciliation](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md).

## 2. Lever ranking

| Rank | Lever | Impact and risk | Time to evidence |
|---:|---|---|---|
| 1 | **Causal retention / next-use prediction** within isolated pools | Largest plausible byte lever, but high prediction and cache-pollution risk. At 86 slots/block, offline Belady reduced **arena-proxy** misses 57.7%; that is an oracle ceiling for that replay, not attainable source-byte savings. Even if the same fraction applied to 24.3 GB, it would leave **10.28 GB**, above the 8.576 GB budget. | Fast offline screen; runtime proof requires live A/B. |
| 2 | **Demand-prioritized, byte-aware prefetch admission** | Can reduce exposed stalls and wasted reads; cannot make required bytes disappear. High-cache example wasted 2.03 GB, only **4.8%** of its total source traffic. Candidate coverage is not timely cache residency. | Fast causal trace screen; moderate runtime work. |
| 3 | **Actual-extent storage and staging path** | Measure before designing. The synthetic 3.35 GB/s versus observed 2.70 GB/s device-window rate suggests at most ~24% relative headroom for those unlike measurements, not a demonstrated gain. Coalescing can also read extra bytes. | Fast offline storage-only benchmark; Metal I/O integration is higher risk. |
| 4 | **Cache capacity / reserves** | Limited by memory and swap gates. At 100 slots/block, the recorded LRU proxy improved only **9.9%** and needed ~10.08 GB arena; 10,500 MiB configuration refused before Ready. A static equal-budget block shuffle saved only **1.35%** proxy bytes. | Existing evidence already disfavors a large benefit; allocation accounting is cheap. |
| 5 | **Adaptive verification width** | Exactness-sensitive and likely incremental: fixed2 versus fixed3 was **+0.77%** ratio-of-sums and ~7% fewer total source reads in the reported comparison. Sampled mode has a separate, unresolved distribution gate. | Moderate; do not infer sampled validity from greedy text. |
| 6 | **Other layouts or compute architectures** | Lossless compressed cache, hot-set pinning, CPU/GPU split, or a different expert layout may help only if measured bytes and cost justify them. Replication consumes scarce capacity; CPU and GPU share the same memory and storage, so it creates no independent bandwidth. | High design risk; screen using traces and memory accounting first. |

Keep isolated pools: the matched short-workload comparison measured **11.492 versus 8.439 tok/s** median and ~38% more demand source bytes for shared pools. Keep the tested no-cache setting as the current baseline, subject to acceptance testing. [Cache screen](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3m-miss-gap-and-cache-budget-screen.md).

## 3. Three experiments

These are proposed work, not results. Any new implementation or coverage claim needs a spec task under the repository workflow. All live experiments require one model process at a time, direct launch, the live guard, peak OS `phys_footprint` ≤17.5 GiB, and zero host swap growth.

### Experiment 1 — offline causal retention and admission screen

**Hypothesis:** a policy using only information available at each decision can reduce total byte-weighted misses enough to justify runtime integration, without consuming extra cache.

Start with the existing paired trace and the existing replay, which runs without a model:

```sh
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb \
  --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --request 1 --phase decode --capacities 86,92,100,128
```

This command is an **existing baseline/oracle capacity screen**, not the proposed causal predictor evaluation. Extend the analysis as a new spec task using the paired route, slot, and decode traces. Preserve event time, cache warmup and leases; expose a candidate only after its actual publication; reject ambiguous candidate-to-read joins instead of guessing. Compare baseline ARC where reproducible, LRU, causal recency/history and available DFlash candidate protection, with Belady labeled solely as an oracle reference. Split prompts or windows for policy selection and held-out evaluation.

- **Metrics:** demand and prefetch source bytes where joins are unambiguous; unknown-byte fraction; arena-proxy misses separately; useful, late and unused prefetch bytes; evictions, resident hits, and deadline coverage; all per output and per window. Retain 86 slots/block and measured arena budget as the primary comparison.
- **Quantitative target:** the eventual live system needs total physical reads ≤**8.576 GB/128 outputs** at 3.35 GB/s. Do not claim that threshold has been met from an arena proxy.
- **Falsify promotion:** no consistent held-out byte improvement over baseline; improvement depends on future routes, unavailable candidate timing, unlimited lookahead, or unknown joins; or prefetch/pollution erases the saved demand bytes.
- **Runtime touchpoints if justified:** [ExpertStore::Impl::planCandidateAdmissions and planAhead](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1254), and [SlotRecycler::claim](/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:232).
- **Exactness gate:** policy must never change routed experts or weights, must fall back to demand reads on misses and failures, and must preserve leases and rollback. Test those invariants, then compare native greedy token IDs with target-only and validate sampled target distribution. Deliberately break the path under test and observe a diagnostic failure before claiming coverage.

The trace adapter is explicitly identified as missing in the [route-capture report](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/report.md); a proxy-only replay cannot establish live throughput.

### Experiment 2 — storage-only replay of actual extents

**Hypothesis:** actual expert piece sizes, alignment, queueing, or avoidable repacking explain enough of the difference between the device-window rate and synthetic 3.35 GB/s to improve delivery without excess reads.

Using only existing shard files and captured unambiguous source extents, replay the **observed size and alignment distribution** with `F_NOCACHE`, controlled queue depths, and candidate coalescing limits. Include bytes read beyond requested extents, elapsed time, latency distribution and whole-device counters; compare the existing 1 MiB harness baseline. No model or GPU process is needed.

- **Metrics:** effective requested and physical GB/s, amplification ratio, p50/p95 read latency, actual extent-size distribution, CPU cost and swap delta. Measure any staging or repack cost separately.
- **Expected impact:** unknown. **3.35 GB/s is a comparison point, not a forecast.** At unchanged 24.3 GB demand, 50 tok/s would require at least **9.49 GB/s** before prefetch and other traffic.
- **Falsify promotion:** effective throughput is unchanged within repeat spread, or coalescing’s extra bytes erase latency savings. Reject a 4–5× claim based solely on worker-count tuning.
- **Code touchpoints:** [ExpertStore::Impl::readPiece and stage](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1068), and its demand/prefetch scheduling in [ExpertStore::Impl::load](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1811).
- **Exactness gate:** byte-for-byte equality of each reconstructed expert projection against the existing path, including partial reads, alignment boundaries, errors and fallback; then native greedy and sampled gates if the runtime path changes. A Metal I/O proposal must meet the same gates.
- **Spec task:** yes for a new replay harness or runtime storage change.

### Experiment 3 — one live candidate, end-to-end

**Hypothesis:** the best causal candidate from experiment 1, optionally using a storage improvement independently justified by experiment 2, reduces physical traffic and complete decode wall without changing output semantics.

First A/B the retention/admission change alone against the isolated, bounded:1 baseline; do not bundle unproven changes. Use interleaved A/B runs with trace-off throughput controls and a separate trace-on diagnostic. Run **≥1,000 generated tokens each for greedy and sampled**, across representative prompts and context lengths.

- **Metrics:** native output IDs / complete decode wall, median and spread; output IDs/cycle; demand **and** prefetch source bytes/output; useful/unused/late prefetch; device-window reads, with its system-wide scope; peak OS footprint and swap growth. Report TTFT separately.
- **Expected impact:** no defensible tok/s prediction until experiments 1–2 establish savings and timing. For 50 tok/s, total reads must fit the measured production bandwidth budget and complete mean decode time must be ≤20 ms/output.
- **Falsify:** no repeatable improvement beyond run spread, bytes merely shift from demand to prefetch, memory/swap gate fails, or correctness fails. A 128-token success is diagnostic, not acceptance.
- **Exactness gate:** greedy IDs equal a target-only reference; sampled decoding must preserve the target conditional distribution, including non-one-hot draft probabilities, rejection and residual sampling. Exercise production `Sampling::addVerify` and `Sampling::addAcceptance`, plus runtime wiring; statistical tests supplement rather than replace a correctness argument. Any adaptive-width change also touches [Runtime.cpp](/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp) and [VerifyBudget.cpp](/private/tmp/splash-s2-integrated/runtime/model/VerifyBudget.cpp).
- **Spec task:** yes. Sabotage the relevant production path and observe the test fail before claiming coverage.

## 4. Rejected routes

- **Prefetch alone as a 50 tok/s solution:** it moves reads in time; it does not remove their steady-state bandwidth cost. Widening blindly already produced **5.90 tok/s** and **15.45 GB unused prefetch**.
- **Perfect future routes as an implementation:** Belady and completed-trace lookahead are useful upper bounds only. The older 117–122 tok/s claim used hardcoded timing, synthetic ground truth and future trace routes; its own [implementation notes retract it](/Users/zayaantaha/coding/kaplumba/spec/splash-dflash-50tps-100cache/implementation_notes.md:12).
- **Transferring the 99% result across models:** the earlier infeasibility analysis concerns **IQ2_XS**, different routes and a different memory cap. It is warning evidence, not a mathematical proof for this IQ3_S target. Its successor’s reported simulated hits are not live 50 tok/s evidence either. [Handover](/Users/zayaantaha/coding/kaplumba/spec/splash-expert-cache-predictor-99/handover.md).
- **More cache by weakening the footprint guard, accepting swap, shortening required context, or adding lossy quantization:** these violate the stated gates. INT8 KV is explicitly approved for this brief; further lossy transforms are not.
- **Treating visible-text equality, candidate coverage, hit rate, source-byte counters, or a zero-gap calculation as proof of target-only parity, physical I/O, or achieved throughput.**

## 5. What is established, and what must change

For the **current 24.3 GB demand volume**, the conditional proof is straightforward: at 3.35 GB/s, even before prefetch, reading it requires ~7.25 s for 128 outputs, so **50 tok/s is impossible for that traffic and bandwidth**. The same trace’s zero-host-gap residual also exceeds the 2.56 s target. Neither fact proves a universal impossibility: a causal policy could change routes’ residency and source traffic, actual extent bandwidth remains unmeasured, and compute/yield can change.

The best **measured** point is the isolated-cache short greedy median of **11.492 tok/s**, under memory-pressure warning, with reported process footprints below the cap and zero swap growth in those isolated runs. It has not established the requested 1,000-token greedy and sampled exactness or resource acceptance. There is no evidence-based “best achievable” global maximum yet.

If the causal screens cannot approach the required total-byte budget, reaching 50 requires at least one material change: **more effective storage bandwidth**, **more resident expert capacity within a larger-memory machine and appropriately revised process limit**, or a **user-approved change to model/quality constraints**. At current demand volume, storage alone needs at least **9.49 GB/s**, plus bandwidth for prefetch and other reads; at 3.35 GB/s, total physical traffic must fall to **67 MB/output**. Any proposed hardware or model change still needs live exactness, throughput, footprint and swap validation.
tokens used
39,931
# Splash IQ3_S decode strategy review

**The evidence does not prove that 50 tok/s is impossible for every exact implementation on this machine. It does show that the current read volume and measured storage rate cannot support it, and that prefetch alone cannot close the gap.** The best measured candidate is approximately **11.49 tok/s median** on a short greedy workload; it is not yet an accepted ≥1,000-token greedy and sampled operating point.

The highest-value next step is a **causal, byte-weighted replay of the existing paired trace**. It should determine whether information available before an eviction or read can materially reduce total source bytes at the existing cache budget. Only then should a retention or admission policy go into the runtime.

## 1. Bound and scope check

For 128 output tokens at 50 tok/s, the decode window is **2.56 s**. At **3.35 GB/s**, the storage budget is:

\[
2.56 \times 3.35 = 8.576\ \text{GB},\quad 67.0\ \text{MB/output}.
\]

The brief’s arithmetic is correct, subject to the scopes below:

| Comparison | Bytes / 128 outputs | Required reduction to 8.576 GB |
|---|---:|---:|
| Isolated-cache **demand source** reads | 24.28–24.32 GB | **64.7–64.8%** |
| Separate whole-device decode window | 30.693 GB | **72.1%** |
| Separate high-cache **demand source** reads | 38.073 GB | **77.5%** |
| Same high-cache request, demand **plus prefetch** | 42.242 GB | **79.7%** |

At 5 GB/s, the budget is 12.8 GB, or **47.3% less** than 24.3 GB. All of these use decimal GB; the cache and RAM capacities quoted in GiB or MiB must not be mixed into those calculations.

**The important scope correction:** the 24.3 GB is demand-only *source-read accounting*. Prefetch also consumes storage bandwidth. The actual condition is on **total physical reads**, including useful and unused prefetch, read amplification, and other traffic during decode. Nor can the 24.3 GB demand counter and the 30.693 GB device window be added or treated as measurements of the same request: they came from separate captures with different instrumentation and workload setup. The device counter is system-wide; its small idle baseline does not rule out model-induced swap or other pressure-related I/O. See the [isolated/shared comparison](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md) and [device-read budget](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3aa-physical-read-budget-20261102/report.md).

The **17.9 tok/s** figure follows from 24.3 / 3.35 = **7.25 s**, then 128 / 7.25 = **17.6 tok/s**; using 24.0 GB gives the brief’s **17.9 tok/s**. This is a conditional steady-state I/O bound if those source bytes all become physical reads and 3.35 GB/s applies to the actual access stream. Perfect overlap does not remove the total-byte requirement, although a finite measurement can benefit from work done before its decode window.

The 3.35 GB/s measurement is **not a proven ceiling for production expert reads**: it used aligned, nonrepeating **1 MiB** no-cache random `pread` extents, not the actual expert extent-size, alignment, staging, and scheduling distribution. It plateaued near 3.35 GB/s at 8–64 workers, so more workers alone look weak, but an extent-replay measurement is needed. [Storage screen](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/report.md).

The **48.44 tok/s** zero-host-gap figure is also a counterfactual for one trace, not a universal compute ceiling. At its observed yield, 50 tok/s requires **47.41 ms/cycle**, versus **48.93 ms/cycle** after subtracting measured host gaps: about **3.1% less residual time** is still needed. Different verification yield, scheduling, or kernels could change it. The gaps are not all proven SSD service. [Cycle reconciliation](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md).

## 2. Lever ranking

| Rank | Lever | Impact and risk | Time to evidence |
|---:|---|---|---|
| 1 | **Causal retention / next-use prediction** within isolated pools | Largest plausible byte lever, but high prediction and cache-pollution risk. At 86 slots/block, offline Belady reduced **arena-proxy** misses 57.7%; that is an oracle ceiling for that replay, not attainable source-byte savings. Even if the same fraction applied to 24.3 GB, it would leave **10.28 GB**, above the 8.576 GB budget. | Fast offline screen; runtime proof requires live A/B. |
| 2 | **Demand-prioritized, byte-aware prefetch admission** | Can reduce exposed stalls and wasted reads; cannot make required bytes disappear. High-cache example wasted 2.03 GB, only **4.8%** of its total source traffic. Candidate coverage is not timely cache residency. | Fast causal trace screen; moderate runtime work. |
| 3 | **Actual-extent storage and staging path** | Measure before designing. The synthetic 3.35 GB/s versus observed 2.70 GB/s device-window rate suggests at most ~24% relative headroom for those unlike measurements, not a demonstrated gain. Coalescing can also read extra bytes. | Fast offline storage-only benchmark; Metal I/O integration is higher risk. |
| 4 | **Cache capacity / reserves** | Limited by memory and swap gates. At 100 slots/block, the recorded LRU proxy improved only **9.9%** and needed ~10.08 GB arena; 10,500 MiB configuration refused before Ready. A static equal-budget block shuffle saved only **1.35%** proxy bytes. | Existing evidence already disfavors a large benefit; allocation accounting is cheap. |
| 5 | **Adaptive verification width** | Exactness-sensitive and likely incremental: fixed2 versus fixed3 was **+0.77%** ratio-of-sums and ~7% fewer total source reads in the reported comparison. Sampled mode has a separate, unresolved distribution gate. | Moderate; do not infer sampled validity from greedy text. |
| 6 | **Other layouts or compute architectures** | Lossless compressed cache, hot-set pinning, CPU/GPU split, or a different expert layout may help only if measured bytes and cost justify them. Replication consumes scarce capacity; CPU and GPU share the same memory and storage, so it creates no independent bandwidth. | High design risk; screen using traces and memory accounting first. |

Keep isolated pools: the matched short-workload comparison measured **11.492 versus 8.439 tok/s** median and ~38% more demand source bytes for shared pools. Keep the tested no-cache setting as the current baseline, subject to acceptance testing. [Cache screen](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3m-miss-gap-and-cache-budget-screen.md).

## 3. Three experiments

These are proposed work, not results. Any new implementation or coverage claim needs a spec task under the repository workflow. All live experiments require one model process at a time, direct launch, the live guard, peak OS `phys_footprint` ≤17.5 GiB, and zero host swap growth.

### Experiment 1 — offline causal retention and admission screen

**Hypothesis:** a policy using only information available at each decision can reduce total byte-weighted misses enough to justify runtime integration, without consuming extra cache.

Start with the existing paired trace and the existing replay, which runs without a model:

```sh
ruby spec/splash-iq3-expert-prefetch-50tps/tools/iq3_slot_cache_replay.rb \
  --trace spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz \
  --request 1 --phase decode --capacities 86,92,100,128
```

This command is an **existing baseline/oracle capacity screen**, not the proposed causal predictor evaluation. Extend the analysis as a new spec task using the paired route, slot, and decode traces. Preserve event time, cache warmup and leases; expose a candidate only after its actual publication; reject ambiguous candidate-to-read joins instead of guessing. Compare baseline ARC where reproducible, LRU, causal recency/history and available DFlash candidate protection, with Belady labeled solely as an oracle reference. Split prompts or windows for policy selection and held-out evaluation.

- **Metrics:** demand and prefetch source bytes where joins are unambiguous; unknown-byte fraction; arena-proxy misses separately; useful, late and unused prefetch bytes; evictions, resident hits, and deadline coverage; all per output and per window. Retain 86 slots/block and measured arena budget as the primary comparison.
- **Quantitative target:** the eventual live system needs total physical reads ≤**8.576 GB/128 outputs** at 3.35 GB/s. Do not claim that threshold has been met from an arena proxy.
- **Falsify promotion:** no consistent held-out byte improvement over baseline; improvement depends on future routes, unavailable candidate timing, unlimited lookahead, or unknown joins; or prefetch/pollution erases the saved demand bytes.
- **Runtime touchpoints if justified:** [ExpertStore::Impl::planCandidateAdmissions and planAhead](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1254), and [SlotRecycler::claim](/private/tmp/splash-s2-integrated/runtime/model/SlotRecycler.cpp:232).
- **Exactness gate:** policy must never change routed experts or weights, must fall back to demand reads on misses and failures, and must preserve leases and rollback. Test those invariants, then compare native greedy token IDs with target-only and validate sampled target distribution. Deliberately break the path under test and observe a diagnostic failure before claiming coverage.

The trace adapter is explicitly identified as missing in the [route-capture report](/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/report.md); a proxy-only replay cannot establish live throughput.

### Experiment 2 — storage-only replay of actual extents

**Hypothesis:** actual expert piece sizes, alignment, queueing, or avoidable repacking explain enough of the difference between the device-window rate and synthetic 3.35 GB/s to improve delivery without excess reads.

Using only existing shard files and captured unambiguous source extents, replay the **observed size and alignment distribution** with `F_NOCACHE`, controlled queue depths, and candidate coalescing limits. Include bytes read beyond requested extents, elapsed time, latency distribution and whole-device counters; compare the existing 1 MiB harness baseline. No model or GPU process is needed.

- **Metrics:** effective requested and physical GB/s, amplification ratio, p50/p95 read latency, actual extent-size distribution, CPU cost and swap delta. Measure any staging or repack cost separately.
- **Expected impact:** unknown. **3.35 GB/s is a comparison point, not a forecast.** At unchanged 24.3 GB demand, 50 tok/s would require at least **9.49 GB/s** before prefetch and other traffic.
- **Falsify promotion:** effective throughput is unchanged within repeat spread, or coalescing’s extra bytes erase latency savings. Reject a 4–5× claim based solely on worker-count tuning.
- **Code touchpoints:** [ExpertStore::Impl::readPiece and stage](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1068), and its demand/prefetch scheduling in [ExpertStore::Impl::load](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp:1811).
- **Exactness gate:** byte-for-byte equality of each reconstructed expert projection against the existing path, including partial reads, alignment boundaries, errors and fallback; then native greedy and sampled gates if the runtime path changes. A Metal I/O proposal must meet the same gates.
- **Spec task:** yes for a new replay harness or runtime storage change.

### Experiment 3 — one live candidate, end-to-end

**Hypothesis:** the best causal candidate from experiment 1, optionally using a storage improvement independently justified by experiment 2, reduces physical traffic and complete decode wall without changing output semantics.

First A/B the retention/admission change alone against the isolated, bounded:1 baseline; do not bundle unproven changes. Use interleaved A/B runs with trace-off throughput controls and a separate trace-on diagnostic. Run **≥1,000 generated tokens each for greedy and sampled**, across representative prompts and context lengths.

- **Metrics:** native output IDs / complete decode wall, median and spread; output IDs/cycle; demand **and** prefetch source bytes/output; useful/unused/late prefetch; device-window reads, with its system-wide scope; peak OS footprint and swap growth. Report TTFT separately.
- **Expected impact:** no defensible tok/s prediction until experiments 1–2 establish savings and timing. For 50 tok/s, total reads must fit the measured production bandwidth budget and complete mean decode time must be ≤20 ms/output.
- **Falsify:** no repeatable improvement beyond run spread, bytes merely shift from demand to prefetch, memory/swap gate fails, or correctness fails. A 128-token success is diagnostic, not acceptance.
- **Exactness gate:** greedy IDs equal a target-only reference; sampled decoding must preserve the target conditional distribution, including non-one-hot draft probabilities, rejection and residual sampling. Exercise production `Sampling::addVerify` and `Sampling::addAcceptance`, plus runtime wiring; statistical tests supplement rather than replace a correctness argument. Any adaptive-width change also touches [Runtime.cpp](/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp) and [VerifyBudget.cpp](/private/tmp/splash-s2-integrated/runtime/model/VerifyBudget.cpp).
- **Spec task:** yes. Sabotage the relevant production path and observe the test fail before claiming coverage.

## 4. Rejected routes

- **Prefetch alone as a 50 tok/s solution:** it moves reads in time; it does not remove their steady-state bandwidth cost. Widening blindly already produced **5.90 tok/s** and **15.45 GB unused prefetch**.
- **Perfect future routes as an implementation:** Belady and completed-trace lookahead are useful upper bounds only. The older 117–122 tok/s claim used hardcoded timing, synthetic ground truth and future trace routes; its own [implementation notes retract it](/Users/zayaantaha/coding/kaplumba/spec/splash-dflash-50tps-100cache/implementation_notes.md:12).
- **Transferring the 99% result across models:** the earlier infeasibility analysis concerns **IQ2_XS**, different routes and a different memory cap. It is warning evidence, not a mathematical proof for this IQ3_S target. Its successor’s reported simulated hits are not live 50 tok/s evidence either. [Handover](/Users/zayaantaha/coding/kaplumba/spec/splash-expert-cache-predictor-99/handover.md).
- **More cache by weakening the footprint guard, accepting swap, shortening required context, or adding lossy quantization:** these violate the stated gates. INT8 KV is explicitly approved for this brief; further lossy transforms are not.
- **Treating visible-text equality, candidate coverage, hit rate, source-byte counters, or a zero-gap calculation as proof of target-only parity, physical I/O, or achieved throughput.**

## 5. What is established, and what must change

For the **current 24.3 GB demand volume**, the conditional proof is straightforward: at 3.35 GB/s, even before prefetch, reading it requires ~7.25 s for 128 outputs, so **50 tok/s is impossible for that traffic and bandwidth**. The same trace’s zero-host-gap residual also exceeds the 2.56 s target. Neither fact proves a universal impossibility: a causal policy could change routes’ residency and source traffic, actual extent bandwidth remains unmeasured, and compute/yield can change.

The best **measured** point is the isolated-cache short greedy median of **11.492 tok/s**, under memory-pressure warning, with reported process footprints below the cap and zero swap growth in those isolated runs. It has not established the requested 1,000-token greedy and sampled exactness or resource acceptance. There is no evidence-based “best achievable” global maximum yet.

If the causal screens cannot approach the required total-byte budget, reaching 50 requires at least one material change: **more effective storage bandwidth**, **more resident expert capacity within a larger-memory machine and appropriately revised process limit**, or a **user-approved change to model/quality constraints**. At current demand volume, storage alone needs at least **9.49 GB/s**, plus bandwidth for prefetch and other reads; at 3.35 GB/s, total physical traffic must fall to **67 MB/output**. Any proposed hardware or model change still needs live exactness, throughput, footprint and swap validation.
