# Implementation notes — spec/ideas-25tps/58

## Coordinator facts (2026-11-16)
- Read first: spec 50 notes ("Floor analysis", M64/KS64 negative, 7.7 TFLOPS practical peak), spec 52 notes (T0/T6
  profiles, harness, op_trace.diff), spec 57 notes (correction: baseline 12.55 s, T4 13.85 s single run).
- Engine repo: `~/.kaplumba/dev/wt-gpufloor` branch agent/gpufloor head e67ec88 (spec 57 T4). Build:
  `make -j8 build/splash build/splash.metallib` (~25 s warm; grep `error:`).
- Exact GPU-only floor for paste5k ≈ 9.9 s (≈485 tok/s). 800 tok/s = 5.99 s for 4,788 tokens; needs extra
  compute (ANE, T5) on top of a GPU at its floor.
- Harness port 19058 (spec 52 = 19052, spec 49/51 = 19049). modellock serializes model processes.

## T0 (2026-11-16, Haiku agent) — BLOCKED at identity gate, no product change
- Worktree: `~/.kaplumba/dev/wt-58`, branch `agent/prefill-58` at e67ec88 (no commits; engine tree clean).
  Build: `make -j8 build/splash build/splash.metallib` in wt-58 = 27.9 s, no errors. `build-ref/` = splash,
  splash.metallib, host-step.metallib and their `.config` files, copied from that build (build-*/ is gitignored).
- Identity run on build-ref (`bench/ident.py evidence/t0/ident build-ref`) did NOT load the model:
  `error: runtime bootstrap failed [resource_assembly/memory_planning]: the floors of the memory plan require
  18263645192 bytes but the Metal memory budget is 17995923456 bytes`. Engine exited in <1 s; no model process left.
  Log: `evidence/t0/ident-build-ref-server.log`.
- Root cause: the engine's hard budget is `recommendedMaxWorkingSetSize - max(1 GiB, 2%)`. That value is now
  19069665280 B (was 24117248000 B in every earlier evidence file, 207 files across specs 24-57). Metal query
  reproduced 3 times (`evidence/t0/recommended-working-set.txt`). Floors at `--max-context 16384` need
  18.26 GB, so the plan does not fit. Harness flags were not changed.
- Probable cause, unverified: the Virtualization.framework VM XPC (pid 9409, started 6:16 PM) on this box; the
  drop is 4.70 GiB. Stopping it would test that; the agent did not touch it.
- Not run: op-trace profile (needs a model load), ABAB, sabotage. Nothing was judged, so no accept/reject.
- Options for the user: (a) free the 4.7 GiB (stop the VM or other large process) and re-run T0; or (b) approve a
  harness-wide `--max-context` change (16384 → lower, paste8k must still fit) used by both arms, which would be a
  spec amendment because it changes the measured configuration. The agent has not chosen (b).
- Model lock and harness were used exactly as written (ident.py via modellock). Only one model process was started
  and it exited at load.

## Coordinator: T0 blocker root cause (2026-11-16 22:25)
- NOT the VM. `recommendedMaxWorkingSetSize` = 24117248000 B in old evidence = exactly `iogpu.wired_limit_mb=23000`
  (23000 MiB; see spec/4bpw-hardware-decode-feasibility notes:360,416). `sysctl iogpu.wired_limit_mb` is now 0 (reset;
  box up since 15:19), so Metal falls back to the default 19.07 GB. Fix: `sudo sysctl iogpu.wired_limit_mb=23000`
  (needs the user's password; not persistent across reboot). Docker VM (pid 9409, 2 GB guest, 780 MB RSS) left alone.

## T0 update (2026-11-16, after coordinator fix: iogpu.wired_limit_mb = 23000)
- Metal recommendedMaxWorkingSetSize back to 24117248000 (scratch Metal query). Blocker cleared; the earlier
  19069665280 reading was the reset of `iogpu.wired_limit_mb` to 0 after reboot (coordinator, notes 1610a198), not
  the VM. Lesson: check `sysctl -n iogpu.wired_limit_mb` before any load.
- Identity, build-ref, `evidence/t0/ident/build-ref.json`: short 6da908628e8e94c681eeb7d13b395863, chat4
  c351f25aec70024bfccf3b8a4b4fe762, mid f9ffc9b414f9eae148f9dff3ea6fa8a1, paste5k 47452f3071195907d4b76af5ab70ec7e.
  All four match the spec's reference md5s.
- Profile: `build-prof/` = e67ec88 + bench/op_trace.diff (`make BUILD=build-prof`, patch reverted in wt-58 after
  build; build-*/ is gitignored). One paste5k request, `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_OP_TRACE=...`. Trace:
  `evidence/t0/op-trace.txt` (13,001 lines). Run TTFT 13.6 s with the profiler on (not a timing result).
  GPU window 11,984 ms span, 11,969 ms busy (99.9%), idle 473 ms in 6,009 gaps; 349 ms of
  it in 72 gaps over 1 ms, 328 ms of it before `moe_expert_load`.
- Refreshed time table (window busy, ms; spec 52 T6n figure in brackets):
  - dense gguf_prefill, all formats: 2088 q80 + 1369 q6k + 588 q5k + 367 iq4xs + 331 q4k + 46 bf16 + 38 af4g64
    = 4,827 [4,830] (matches).
  - hc-down = q80 grid 13x5x1 (N=320, 65 threadgroups): 408 ms over 194 dispatches [spec: ~560 ms]. The
    other q80 shapes: 13x40 746, 13x160 307, 12x40 332, 13x160 q6k 354, 13x256 q6k 321.
  - MoE gate_up + down: m32l_gate_up_mixed 1961 + m32l_a 1373 + gate_up 1014 = 4,348 [4,340] (matches).
  - moe_expert_load 486 [470]; moe_gather_rows_list 107 [470]: R3's 0.47 s was mis-attributed; the gather is
    107 ms here (1149 dispatches, 93 us each). Expect T3 to save at most ~0.1 s.
  - attention (sparse kv2 g12 557 + qkv 24 + reduce 21 + gate 9 + store 3) = 614 [560].
  - gdn (scan 413 + gate 28 + prepare 38) = 479 [420].
  - indexer (score 342 + select 24 + project 2) = 368 [360].
  - router (gguf_float_bf16_f32 171 + route 49 + group 9) = 229 [170].
  - hyper_connection (combine 153 + norm_loaded 146 + mix 86 + low/stream/init 5) = 390 [360].
  - moe_combine 83, embed/ngram/draft misc ~20.
- Divergence from spec table: hc-down is 0.41 s not 0.56 s; the gather is 0.11 s not 0.47 s. R1's ceiling is
  therefore smaller than planned (~0.2-0.3 s if it reaches full-core speed, not 0.5 s).
- Lookahead: the server log prints `depth=1`, and that is the default. `lookaheadDepth()`
  (runtime/model/ExpertLookahead.hpp:63) returns 1 unless `SPLASH_LOOKAHEAD_DEPTH` is set. So spec 57 T4 "2-layer
  ahead" is an opt-in env setting, not the default, and the harness does not set it. Open question for the
  coordinator: is depth 2 wanted as default (it is a spec 57 claim; it changes SSD reads, memory and identity must
  be re-checked).
- Status of the rest: T1-T4 not started in this session. T1 risk: split-K changes fp32 reduction order, which
  can flip bf16 outputs, so the md5 gate may reject it even when correct. Its partials need scratch, and fp_peak may not rise.

## T5 — ANE feasibility (R5), research only, no product change (2026-11-16)

Verdict: **NO-GO** for exact prefill. ANE runs fp16 dense matmuls at 1.7-11 TFLOPS depending on shape, but
(a) GGUF Q8_0/Q4_K/Q5_K/Q6_K have no exact ANE weight format, (b) ANE results differ from the GPU's fp16-in/fp32-acc
result on ~44% of elements (1 ulp or more), and (c) the ANE error is an absolute floor (~5e-4 rms) that dominates
small-magnitude layers. Even if all dense work could be shared optimally, the projected paste5k TTFT is ~10 s, not 6 s.

### Environment and method
- M4 Pro, macOS 27.0 (26A5425a), Swift 6.4.2, coremltools 9.0, numpy 2.0.2, torch 2.8.0 (throwaway venv in the
  session scratchpad; generators are `t5/tools/*.py`). Core ML `computeUnits = .cpuAndNeuralEngine`.
- Timing harness: `t5/ane_bench/main.swift` (Swift; compiled with `swiftc -O`). Prints the MLComputePlan device of
  every op (`deviceUsage(for:).preferred`), median/min/max over N predictions, TFLOPS = 2*M*K*N / t.
- Shapes: M=2048 rows; dense K x N = 2560x6144, 6144x2560, 10240x320 (spec 58 R5 list).
- `pgrep -f '[s]plash serve-native'` was empty before every run. No LLM was loaded. The GPU load is the spec 50
  matrix-FMA peak loop (`t5/gpu_load/sg_peak_benchmark.mm`, copy of `dev/benchmarks/sg_peak_benchmark.mm`), NOT the
  q80 kernel; it is compute-only (no device-memory traffic inside the loop), so it does not model bandwidth contention.
- Burst lengths: GPU bursts ~29 s (rounds=120), ANE loops ~20 s; all under 60 s.

### Placement and speed (M=2048, fp16 activations)
```text
weight form                          device    K x N        TFLOPS (median, ANE alone)
fp16 linear                          ANE       2560x6144    10.99   (5.86 ms)
fp16 linear                          ANE       6144x2560     3.88   (16.6 ms)
fp16 linear                          ANE       10240x320     1.68   (7.98 ms)
fp16 conv1x1 NCHW [1,K,1,M]          ANE       2560x6144    11.31
int8 per-ROW blockwise (block=K)     ANE       2560x6144    14.40   (ops: const-folded + linear on ANE)
int8 per-row affine (iOS16 op)       ANE       2560x6144    14.27
int8 blockwise block 32/64/128/256/512  CPU    2560x6144     6.9 (CPU, not ANE)
int8 blockwise block 32 (Q8_0 layout), conv NCHW  CPU  2560x6144  2.96
```
Placement check is honest: the CPU-placed rows are a live negative control (the same reporter prints CPU=1 for them).
Full sweep: `evidence/t5/ane_placement_timing.log`.

### GPU + ANE concurrency (ABAB, `t5/run_gpu_concurrency.sh`, log `evidence/t5/gpu_ane_concurrency.log`)
```text
                       GPU matrix-FMA peak (sg_fma / mpp_fma)   ANE fp16 2560x6144 median
GPU alone   A1 / A2     7.40 / 7.37 ,  7.48 / 7.37  TFLOPS        (ANE alone B1/B2: 10.92 , 10.92)
concurrent  C1 / C2     7.48 / 7.37 ,  7.46 / 7.37  TFLOPS        ANE 9.43 (C1), 9.68 (C2)
```
- GPU throughput change with the ANE busy: none measurable (within 1%, inside the 7.16-7.66 per-round spread).
- ANE throughput change with the GPU busy: -12% to -14% (10.9 -> 9.4-9.7 TFLOPS).
- Caveat: the GPU load has no device-memory traffic; a real q80 GEMM reads weights and may contend harder.

### Exactness (`evidence/t5/exactness.json`, `acc_emulate.json`)
Reference = GPU semantics: weights fp16(fp32(d)*q) (what `gguf_linear` stages as `threadgroup half`), x fp16,
fp32 accumulate, output rounded to fp16. The ANE output is fp16.
```text
layer              bit-identical   <=1 ulp   >=2 ulp   max |err| (abs)   mean |err|
2560x6144           55.8%           85.8%     14.2%    2.3e-3  (|ref|<=5.1)  2.4e-4
6144x2560           55.8%           85.8%     14.2%    3.1e-3  (|ref|<=8.0)  3.7e-4
10240x320           56.0%           85.9%     14.1%    4.5e-3  (|ref|<=10.7) 4.8e-4
```
- Accumulation type: NOT fp16. On a 16x512 subset of the 2560x6144 layer, sequential fp32 accumulation matches
  the ANE best (54.4% bit-equal; max diff 1 fp16 ulp). Sequential fp16 products+sums: 3.2%. fp32-chunk then fp16
  sums: 12-34%. So the ANE keeps wider accumulation, but it does not reproduce the GPU's order, so the 44% of
  elements that differ are order/rounding effects, not fixable by any fp16 weight choice.
- Constant-weight probe (K=10240, x=1, exact = 10240*fp16(w)): relative bias w=1: 0%, w=0.1: +0.024%,
  w=0.01: +0.076%, w=1e-3: +0.67%, w=1e-4: +6.8% (exact 1.02417, ANE 1.09375). Same-sign x=0.5 with w=1e-4: -8.5%.
  Mechanism NOT identified. Fit (hypothesis, not verified): ANE effective weights sit on an absolute grid of about
  2^-17 (1e-4 -> 14 * 2^-17 = 1.068e-4; 1e-3 -> 132 * 2^-17).
- Random-sign weights, K=10240, output rms vs fp32 reference:
  ```text
  weight scale s   output rms   ANE abs err rms   relative    bit-equal to fp16(ref)
  1                 101         2.1e-2            2.1e-4      97.4%
  1e-2              1.01        5.0e-4            5.0e-4      38.0%
  1e-3              0.101       5.1e-4            5.1e-3       4.4%
  1e-4              0.0101      5.7e-4            5.6e-2       0.4%
  ```
  The absolute error is roughly constant (~5e-4) whatever the weight scale, so small-magnitude layers and small
  logits get large relative errors. This is the blocking quality issue.
- Sabotage of the metric (AGENTS 3.3): scaling the reference by (1+2^-9) drops bit-identity from 55.8% to 1.5%;
  shifting one of 6144 columns by 0.001 changes it only to 55.77% (metric is column-sensitive as expected).
- Token identity: NOT tested. The model is not loaded (task rule). Because bit-identity is ~56% per element and the
  error is an absolute floor, token-identity cannot be established by construction; it would need a model run in a
  later spec, and the project bar is "no quality loss".

### GGUF block format -> ANE weight format (exact mapping?)
- Q8_0: GPU value stage = fp16(float(d)*q) (`quant_formats.h:223-231`, `QuantInt8`, coef float). An fp16 expansion of
  Q8_0 reproduces that stage exactly (single-rounding check 100% on random pairs). But the ANE does NOT accept
  per-32 blocks: block 32, 64, 128, 256, 512 all fall to CPU. Only per-ROW int8 (block = whole K) is ANE-placed, and
  per-row is not Q8_0 (it drops the per-32 scales), so it is lossy.
- Q4_K / Q5_K: GPU value = fp32(d)*fp32(sc) * q - fp32(dmin)*fp32(mn) (`quant_formats.h:102-118`). An fp16 scale
  cannot hold d*sc: only 18% of random d*sc products are fp16-exact. Not exact.
- Q6_K: scale d*int8 scale; only 12% fp16-exact. Not exact.
- So no GGUF format maps exactly to an ANE int8 format. The only exact ANE route is an fp16 expansion of the
  GPU-staged weights (identical weights, 2 bytes/param), which leaves the accumulation/output error above.

### Memory cost
- Bytes per weight: fp16 2.0; GGUF Q8_0 1.0625; Q6_K ~0.82; Q5_K ~0.69; Q4_K 0.5625; per-row int8 ~1.0.
- An ANE fp16 copy of a 2560x6144 layer = 31.5 MB (Q8_0 = 16.7 MB). If the GPU copy is also kept, the cost is
  +0.94 B/param per ANE layer; if the ANE layer replaces the GPU copy, it is still +0.94 B/param vs Q8_0.
  The product rule is "memory not above today", so this alone blocks adoption without offsetting cuts.
- Measured: the harness process footprint with the fp16 model loaded is 9.7 MB (phys_footprint, `footprint`) and
  9.8 MB with the int8 model, so the weights do not sit in the harness. They live in root daemons (`aned`,
  `ANECompilerService`), which `footprint` cannot read without root. ANE-side memory is therefore NOT measured here.
  Logs: `evidence/t5/footprint_*.log`.

### Projection (estimate, not measured)
- Dense prefill is 4.83 s of GPU work at ~7.4 TFLOPS, about 36 TFLOP. If the ANE could take the share that balances
  its best-case speed (10.9 TFLOPS, reduced to ~9.5 under GPU load), dense time falls to ~2.1 s and paste5k TTFT
  ~10 s (from ~12.5 s). Mixed shapes (3.9 and 1.7 TFLOPS) are slower, so the realistic figure is ~11 s. 800 tok/s
  needs 6.0 s, so ANE alone does not reach it, and exactness and memory fail independently.

### Go / no-go
NO-GO for R5 product integration. Reasons: (1) no exact GGUF->ANE int8 mapping for Q8_0 or K-quants; (2) ANE
output is not bit-identical to the GPU (44% of elements differ) and has a ~5e-4 absolute error floor, violating
"no quality loss"; (3) fp16 expansion costs +0.94 B/param per ANE layer, against "memory not above today";
(4) even optimistically, paste5k TTFT reaches ~10-11 s, not 6 s. Open (not run): a token-identity test of the ANE
path would need a model load, which this task forbade.

### Reproduce
- Generate: `T5DATA=<scratch>/t5data t5venv/bin/python t5/tools/gen_models.py <scratch>/t5data` (then
  `gen_variants.py`, `gen_probe.py`, `gen_mag_probe.py`, `gen_scale_probe.py`, `gen_quant_probe.py`,
  `gen_block_sweep.py`, and `acc_emulate.py` / `analyze.py` for the evidence JSON).
- Build: `swiftc -O t5/ane_bench/main.swift -o <scratch>/ane_bench`; `clang++ -isysroot <sdk> -std=c++20 -O2 -fobjc-arc t5/gpu_load/sg_peak_benchmark.mm -framework Foundation -framework Metal -o <scratch>/sg-peak-benchmark`.
  (The default `xcrun` SDK path was broken on this box; `/Applications/Xcode.app/.../MacOSX27.2.sdk` worked.)
- Run: `t5/run_ane_sweep.sh <scratch>` (ANE alone); `t5/run_gpu_concurrency.sh <scratch> <evidence/t5>` (ABAB + concurrent).
- Raw outputs (~45 MB) kept in `<scratch>/t5raw/`, not committed.
- Dead ends: the first block-size sweep crashed on a Python closure bug (fixed in `gen_block_sweep.py`); the first
  coremltools conversion with `numpy` strided `.T` emitted spurious NaN warnings, fixed by contiguous transposes.

## T2 (2026-11-16) — REJECTED under the strict gate, code reverted; numbers kept
- Lookahead default stays depth 1 (coordinator decision 1).
- Pre-GPU span, measured with env-gated timers (diagnostic patch: `evidence/t2/diag-instrumentation.patch`,
  not committed). Paste5k first command, per prefillAsync: validate+size (lend copy of expert slots) 290-340 ms;
  encode 860 ms, of which the streamed PLE table staging in `Qwen4Steps::preparePrefill` is 830 ms (chunks 0-2 of
  1664/1664/1460 rows: 312 / 238 / ~250 ms, reads 18k rows per chunk from SSD, cache starts cold). Everything else
  (embedding 18 ms, arena, layers, submit) < 60 ms. Later passes ~1 ms each. Total before the first GPU submit ~1.2 s.
  Evidence: `evidence/t2/diag2..7/*/server.log`.
- Change tried: `QwenTarget::prefetchPrefill` hook, called in `Runtime::prefillAsync` before `restoreLentSlots` /
  `sizePrefill`, which starts `SparseRowStore::prefetch` of the command's PLE rows (computed by `qwen4PleRows`
  from item position, tokens and full request history). Goal: overlap the 300 ms lend copy with the SSD reads.
  Exactness: prefetch only warms the cache; the same bytes are staged. Memory: no new allocation.
- Identity (greedy md5, `evidence/t2/ident/t2-prefetch.json`): short, chat4, mid, paste5k all identical to build-ref.
- Sabotage (`evidence/t2/sabotage-ident.log`, build-sab = prefetch rows at position+4096): the engine threw
  "PLE history is shorter than its position" at maximum_prefill and no answer was produced. The identity check
  fails loudly for this sabotage. Note: a prefetch with a *different* but in-range id set would leave identity
  unchanged (a hint cannot change bytes), so identity is not the gate for timing claims; the TTFT ABAB is.
- ABAB ×3 (`evidence/t2/abab/`, log `abab-t2.log`, build-ref (REF) vs build-t2 (NEW), run.py, followup/paste5k/paste8k):

  | metric        | REF r1 / r2 / r3          | NEW r1 / r2 / r3          | REF median (range) | NEW median (range) |
  |---------------|---------------------------|---------------------------|--------------------|--------------------|
  | paste5k TTFT  | 12.71 / 12.90 / 12.29     | 12.45 / 12.61 / 12.17     | 12.71 (12.29-12.90)| 12.45 (12.17-12.61)|
  | paste8k TTFT  | 18.86 / 19.94 / 19.55     | 19.01 / 19.75 / 19.67     | 19.55 (18.86-19.94)| 19.67 (19.01-19.75)|
  | followup t3   | 2.13 / 2.05 / 1.97        | 1.99 / 2.04 / 1.93        | (within noise)     | (within noise)     |
  | fp_peak GB    | 15.02 / 15.02 / 15.03     | 14.96 / 14.96 / 14.95     | 15.02              | 14.96 (not above)  |

  Paired paste5k differences (NEW - REF, same rep): -0.26, -0.29, -0.12 s. All three pairs faster, median -0.26 s (2%).
  Paste8k: no change (+0.15, -0.19, +0.12 s).
- Verdict: the gate says median faster BEYOND SPREAD. Unpooled ranges overlap (REF 12.29-12.90, NEW 12.17-12.61), so
  the gate is not met and T2 is rejected and reverted (engine commits e16ec1c then revert 75d7418, wt-58). The
  paired result is consistent and small; if the coordinator wants it, the decision is a larger ABAB, not a changed gate.
- Memory: fp_peak lower by ~0.07 GB, consistent with no added allocation.
- Reference for T1 and T4 stays build-ref (e67ec88): T2 was not accepted.
- Also: `git checkout` on a file with uncommitted work deleted the new prefetch body once; restored from the
  scratch copy and re-verified byte-identical build (`cmp` vs build-t2). Lesson: commit or stash before any checkout.

## T2 re-gate under Amendment 2 (2026-11-17): ACCEPTED (plain e16ec1c, no T2b)
- T2b (first-chunk PLE, GPU starts, remaining chunks streamed behind GPU) was NOT built: it needs GPU-side event waits
  inside the prefill graph, which is not designed. Per the coordinator's fallback, the plain e16ec1c build was re-gated.
- ABAB ×5, build-ref (REF) vs build-t2 (NEW = e16ec1c), run.py, `evidence/t2/abab5/`, log `abab5-t2.log`:
  - paste5k paired diff NEW-REF (s): -0.306, -0.297, -0.329, -0.245, -0.155; median -0.297; faster 5/5.
  - paste5k TTFT pairs (REF/NEW): 12.72/12.42, 12.91/12.61, 12.27/11.94, 13.00/12.75, 12.13/11.97.
  - paste8k paired % (NEW vs REF): +0.21, -0.91, +1.50, +0.35, -0.58; median +0.21% (≤ +1%: pass).
  - followup turn-3 TTFT: mixed sign, within its own spread (pass).
  - fp_peak GB REF 15.05/15.01/14.97/15.01/15.00, NEW 14.95/15.00/14.96/15.00/14.96: not above (pass).
  - Identity (earlier run, `evidence/t2/ident/t2-prefetch.json`): all 4 md5 match build-ref.
  - Sabotage (`evidence/t2/sabotage-ident.log`): prefetch rows at position+4096 → engine throws, identity fails loudly.
- Reference for T1/T4 is now build-t2 (e16ec1c). Frozen binary: ~/.kaplumba/dev/wt-58/build-t2.
- Engine branch: e16ec1c restored by revert of the revert (75d7418 undone).

## T9 research (R7 MoE limiter, 2026-11-16/17, Opus worker; research only, no product change)

Worktree `~/.kaplumba/dev/wt-58-moe`, branch `agent/prefill-58-moe` (from e67ec88). Probe source
`dev/benchmarks/moe_m32_probe.mm` (+ instrumented kernels appended to `runtime/metal/kernels/shared/moe_gguf.metal`,
suffixes `_v0.._v4` and `_v5`). Evidence in `evidence/t9/`. Binaries and AIR not committed.
Build: `make -j8 build/splash.metallib`; probe: `xcrun -sdk macosx clang++ -std=c++20 -O2 -Iruntime -Idev -fobjc-arc
dev/benchmarks/moe_m32_probe.mm build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit
-framework IOSurface -o build/engine-tests/moe-m32-probe`.

### Harness facts (read before reusing)
- The paste5k kernels are the LISTED m32l passes (`MoE::addRoutedSubset` -> `addExpertsListed`): gate/up
  `moe_expert_gguf_m32l_gate_up[_mixed]` and down `moe_expert_gguf_m32l_a`, one item per tile or per pair (full 32-row
  tile + next tile of the same expert). The probe rebuilds the item list on the CPU from the tile descriptors of a
  full run (same pairing rule). Non-listed `m32_*` kernels are NOT the paste path.
- Trace grids of m32l are `0,0,0` (indirect); row counts were not in the trace. The routing histogram from
  `selectedExperts` disagrees with the tile descriptors (different layout): use the descriptors.
- Variant rename applies only to the MIXED kernel name (`gate_up_mixed`, when gate and up formats differ). With
  identical gate/up formats the name is `gate_up` and the rename does not apply (an early V0-V4 table was invalid for
  gate/up for this reason). Use `iq2s iq3s iq4nl` for variant runs.
- Route order inside tiles comes from atomics: two PROCESSES do not share a tile layout. Bitwise comparisons must run
  in one process (MOE_PROBE_CMP). The first cross-process dump compare showed "differ" and was not a kernel difference.
- Instrumented NOMMA variants are invalid: without the matmul the dequant and loads are dead code and are removed.
  NODEQ also removes the (now dead) payload loads, so NODEQ = matmul + barriers only.
- First use of a new kernel name compiles its pipeline in MTLCompilerService for several minutes (100% CPU, GPU idle).
  A Metal "command completion timed out after 120 seconds" was seen when a command was submitted during such a compile
  (study run, `evidence/t9/study.log`); pre-warm variants in a separate run.
- Pitfall: `until ! pgrep -f 'x'` waiting loops match their own shell command line and never exit. Bracket the pattern
  (`pgrep -f '[x]'`).
- Model-process guard used before every GPU run: `pgrep -f '[s]erver.server|[s]erve-native|[r]un.py|[i]dent.py'`.
  Two probe runs overlapped a model load once (box at 23 GB); no GPU runs since, per coordinator instruction.

### Measurements (flash-next shape, H 2560, I 640, 512 experts, top 10; formats gate/up iq2s/iq3s, down iq4nl; GPU ms)
Listed passes, one dispatch per kernel, single layer, median of 5 (`evidence/t9/decomp.log`):

| rows | exec / live matmul rows | gate_up | down | total | TFLOPS (live) |
|---|---|---|---|---|---|
| 2048 (V0) | 22600 / 20480 (10.4% waste) | 21.51 | 10.24 | 31.73 | 6.2 / 6.6 |
| 2048, NODEQ | same | 19.49 | 9.48 | 28.97 | 6.9 / 7.1 |
| 603 (V0) | 8168 / 6030 (35.5% waste) | 9.35 | 4.28 | 13.63 | 4.2 / 4.6 |
| 603, NODEQ | same | 7.38 | 3.44 | 10.82 | 5.4 / 5.7 |

Findings:
1. Time is proportional to EXECUTED matmul rows, not live rows: down NODEQ 9.48 ms / 22600 = 0.42 us per executed row;
   603 rows 3.44 ms / 8168 = 0.42 us per executed row. That is 7.8 TFLOPS on executed rows = the matmul2d practical peak
   (7.7, spec 50). So the matmul is at its roof; the "5.1-5.3 live" figure is the padding.
2. Dequant plus payload loads cost ~8-9% (NODEQ). Barrier removal (NOBAR): 0% (matches spec 57 T1).
3. Splitting into 10 subset dispatches costs ~5% (33.3 vs 31.7 ms, listed 2048 rows, base).
4. Padding is the only large lever: the 603-row chunk pays 35.5% (every tail rounds to 8/16/32 rows).
5. Two-point time model fitted on the measured V0 runs: T = 1.254 us x executed rows + 6.61 us x items
   (2048: 22600 rows, 512 items, 31.73 ms; 603: 8168 rows, 512 items, 13.63 ms). Only two points: treat as a model.

### Chunking study (CPU-only prediction, `evidence/t9/padding_sim.py`, `padding_sim.csv`)
Engine today: `Runtime::preparePrefill` fills chunks greedily at `chunkRows` = the arena's prefillRows (2048 by default,
RuntimeArenas.hpp:181, Model.hpp:594 prefillTokenBudget 2048), so paste5k (4788 tokens) is 2048 / 2048 / 692, not the
balanced 1664/1664/1371 of spec 52. Uniform-routing model (each row 10 distinct experts uniform over 512; the REAL paste
router is skewed, no routing dump was available, so this is an estimate):

| config | rounding | live rows | exec rows | waste | items | pred. MoE s (raw) | calibrated (x1.149) | vs today |
|---|---|---|---|---|---|---|---|---|
| A today 2048/2048/692 | base 8/16/32 | 47880 | 54782 | 14.4% | 1536 | 3.79 | 4.35 | - |
| B balanced 1596x3 | base | 47880 | 54615 | 14.1% | 1536 | 3.78 | 4.34 | +0.01 s |
| C merged 4788 (one tiling) | base | 47880 | 50670 | 5.8% | 1024 | 3.38 | 3.88 | -0.47 s |
| A + 8-row tails (d) | 8/16/24/32 | 47880 | 53245 | 11.2% | 1536 | 3.69 | 4.24 | -0.11 s |
| B + tails | tail8 | 47880 | 53268 | 11.3% | 1536 | 3.69 | 4.24 | -0.10 s |
| C + tails | tail8 | 47880 | 49698 | 3.8% | 1024 | 3.32 | 3.81 | -0.54 s |

Calibration: 4.348 s measured MoE (gate_up + down, spec 52 T6n) divided by the raw model 3.79 s = x1.149.
Balanced chunks (b) buy nothing: the padding is per expert per chunk and the same count of tails exists.
Merged tiling (c) removes 1/3 of the tails (one tail per expert per layer instead of per chunk) and the per-item
overhead: about -0.47 s on paste5k (estimate). The 8-row tail step (d) alone is about -0.1 s.

Memory implications (lists only, no buffers added): the merged tiling needs one MoE tile scratch sized for
moeMaximumTiles(4788) = ~2.0 k tiles instead of 3 chunks x ~1.15 k tiles (-~40% MoE tile slots); the non-MoE per-row
scratch is sized for 4788 rows once instead of 2048 x 3 chunk slots. Both must be checked against the sizing in
`Runtime::sizePrefill` / `prefillArenaBytes` before any change. No new activation buffer is needed in either case.

### Bitwise status
- 8-row tail variant (v5, R8 step: matmul rows 8/16/24/32): IN-PROCESS BITWISE IDENTICAL to baseline at 2048 rows
  (`evidence/t9/v5-compare-2048.log`: intermediate 0 of 24.9 M elements differ, down 0 of 99.6 M; baseline run 1 vs run 2
  identical). 603-row compare and timing of v5: NOT RUN (GPU hold by coordinator).
- Cross-chunk merged tiling (c): NOT VERIFIED. Expected identical (per-row arithmetic is row-independent in the listed
  path, which has no column-tile branch), but needs an in-process compare of per-route down outputs (routeRows) between
  chunked and merged tilings. The study mode is written (`MOE_PROBE_CHUNKS`, `MOE_PROBE_V5`) but has not run successfully:
  its first run hit the 120 s pipeline-compile timeout (`evidence/t9/study.log`).
- Timing of the chunked-vs-merged configs on the GPU: NOT MEASURED (the predictions above are a model).

### Integration candidates (not implemented)
1. Merged expert tiling across the chunks of one prefill command (c): largest item, predicted -0.47 s on paste5k
   (-12% of MoE). Needs a per-command tile list over all chunks; the routing/gather and combine per chunk stay.
   Verify bitwise per route before any product change.
2. 8-row tail step (d): predicted -0.10 s alone; in-process bitwise identical at 2048 rows; kernels `moe_expert_gguf_m32l_*_v5`
   (`runtime/metal/kernels/shared/moe_gguf.metal`, `moe_item_rows8`).
3. Dequant/load share (8-9%) and barrier (0%): not worth a fix.

### Open
- Coordinator to decide when GPU runs resume: (i) v5 at 603 rows, (ii) the chunked-vs-merged per-route bitwise study,
  (iii) timing of v5 and merged tiling in the listed path.
- The 2048-row per-expert histogram of the real paste5k router is unknown (no dump). Skewed routing changes tail counts.

## T1 hc-down narrow tile (2026-11-17): REJECTED, reverted; numbers kept
- Design: `gguf_prefill_narrow_<f>_a` (2 simdgroups, 64 rows per threadgroup) used when a plain prefill projection's grid is
  under 4 threadgroups per core (only hc-down: 13x5=65 -> 26x5=130). Same per-row arithmetic (rows are independent).
  Patch kept: `evidence/t1/rejected-t1.patch` (wt-58 reverted to c58cec1, nothing committed in the engine repo).
- Identity (`evidence/t1/ident/t1.json`, build-t1 vs build-ref md5): short, chat4, mid, paste5k all match. PASS.
- Sabotage: v1 (drop last row of the narrow chunk) was INEFFECTIVE: owns_rows is per simdgroup, so the identity still passed.
  Recorded as a harness-validity lesson. v2 (narrow tile computes only 32 of its 64 rows) `evidence/t1/sabotage/sab2.json`:
  mid and paste5k md5 change, short and chat4 unchanged. Identity fails loudly. PASS.
- ABAB x5 (`evidence/t1/abab5/`, REF build-t2, NEW build-t1, followup/paste5k/paste8k):
  - paste5k paired NEW-REF (s): +0.13, +0.26, +0.18, +0.15, +0.29; median +0.18; faster 0/5. REJECT.
  - paste8k paired %: +1.06, +0.42, +1.11, +0.63, +0.85 (slower in all 5).
  - followup turn-3 paired (s): +0.04, +0.01, -0.06, +0.23, -0.03 (noise).
  - fp_peak GB REF 14.96/14.94/15.00/14.97/14.94, NEW 14.96/14.96/14.94/15.04/14.99 (not above in the median).
- Reading: 130 narrow threadgroups of 64 threads read the weights twice as often and lose more than the extra occupancy gains.
  Dead end at this shape. Do not retry the 2-simdgroup variant for hc-down.
- Harness notes: the T9 `moe-m32-probe` ran on the GPU for ~40 min across two windows; loads stalled under memory pressure
  (23 GB used, 0.1 GB free) until it exited. Use `bench_common/gpujob.py` for builds (shared model lock).

## T15 / T14 (2026-11-17, Haiku agent, worktree ~/.kaplumba/dev/wt-58-attn, branch agent/prefill-58-attn) — REJECTED, reverted
Reference for the gate: build-t2 (e16ec1c). Candidate: build-t14 (T15 578ac76 + T14a 677ef7b + T14b 762cf27).

### T15 IQ3_S sign permutation (gguf_repack.metal, gguf_repack_group IQ3S case)
- quant_slot(e) is a bit permutation of the 5-bit index (slot bit0=e0, bit1=e1, bit2=e4, bit3=e2, bit4=e3). Two delta swaps
  (index bits 2<->4 mask 0xF0F0 shift 12; then 3<->4 mask 0xFF00 shift 8) reproduce it. Verified in Python on all 32 single bits
  and 10000 random words before the Metal edit.
- Bitwise: moe-load-benchmark arena dumps (gate/up iq3s, down iq4nl, 80 experts) base vs new: IDENTICAL (206,848,000 bytes).
- Sabotage (second delta mask 0xFF00 -> 0xFF0F): 15,341,116 differing bytes. Identity check fails. Restored.
- Microbench ABAB 5 pairs (30 rounds each, median ms): base 1.9785/1.9799/1.9782/1.9836/1.9823, new 1.9637/1.9630/1.9687/1.9629/1.9598
  (-0.8%). The kernel is memory bound (~94 GB/s); the 32-step loop is a small share. The agy GUESS of -0.14 s is not supported.
- Invalid config found: iq3s on the DOWN projection (cols I=640, not a multiple of the 256 block) makes the baseline itself
  non-deterministic (~160k bytes differ between two base runs, concentrated where the meta unit index overflows G/meta_groups).
  Not a gate; only gate/up IQ3_S is a valid test.
- Evidence: spec/ideas-25tps/58-prefill-800-exact/evidence/t15/summary.txt, abab_micro.log. Harness source: scratch
  ~/.kaplumba/scratch/t15 (not committed); the benchmark is dev/benchmarks/moe_load_benchmark.mm compiled by hand (not in native.mk).

### T14 GDN scan (runtime/metal/kernels/prefill/gdn.metal, prefill_gdn_scan fp32 state)
- Scratch harness ~/.kaplumba/scratch/t14/gdn_bench.mm (not committed): full-size scan (16 key / 48 value heads, dim 128), dumps
  output + state for bitwise checks. Base is deterministic (cmp of two base runs identical).
- T14a: q/k/v staged as bfloat in threadgroup memory (values were bf16 in device memory; conversion exact). Threadgroup memory
  17.5 KB -> ~9 KB. 2048 tokens median 4.92 -> 3.88 ms; 692 tokens 1.65 -> 1.32 ms. Bitwise identical at both sizes.
- T14b: block rows staged in a 512-byte tile, flushed as 16-byte stores by 2 threads per token. 2048 tokens 3.60 ms; 692 tokens
  1.22 ms. Bitwise identical at both sizes. Sabotage (staged row index ^1): 22,542,314 differing bytes. Restored.
- Per-scan microbench gain (-27% at 2048) did NOT transfer to the model gate (see below).

### Combined model gate (T15 + T14, build-t14 = 762cf27 + 578ac76 + 677ef7b)
- Identity (bench/ident.py, evidence/t14/ident/t14.json): short 6da908628e8e94c681eeb7d13b395863, chat4 c351f25aec70024bfccf3b8a4b4fe762,
  mid f9ffc9b414f9eae148f9dff3ea6fa8a1, paste5k 47452f3071195907d4b76af5ab70ec7e. All four match. PASS.
- ABAB x5 (run.py, evidence/t14/abab5/r1..r5.log, driver log). Paired NEW-REF seconds:
  - paste5k TTFT: +0.04, -0.22, -0.03, -0.18, +0.01. Median -0.03. Faster in 3/5 (rule needs median < 0 AND >= 4/5 faster): FAIL.
  - paste8k TTFT: -0.20, -0.15, -0.16, -0.15, -0.17. Median -0.16 s (about -0.9%). Faster in 5/5, not slower: PASS.
  - followup turn 3: +/-0.1 s, inside its spread. PASS.
  - fp_peak GB REF 15.04/14.95/15.00/15.00/15.03, NEW 14.96/14.93/15.02/14.94/14.94. Not above. PASS.
- Verdict: REJECTED under the Amendment 2 criterion on paste5k. The paste8k gain is consistent and may be real; the paste5k gain is
  not. Expected paste5k gain from the GDN microbench was about -0.11 s (36 layers x ~1.3 ms x ~2.3 chunk-equivalents), not seen.
  Next step if the coordinator wants T14 kept: separate gate of T14 alone (it carries the real gain) and a longer ABAB.
- Both commits reverted in agent/prefill-58-attn (9f7b761, 35431a9, e46377a). Reference remains build-t2.

### Not done in this session
- T7 (last-layer row restriction, incl. Amendment 4 indexer rows), T13 (hyper-connection fusions) and T12 (sparse attention)
  were not started. Start point for T7: Qwen4ExpTarget.cpp addPrefillLayer / addPrefillQsa / addPrefillEnd (liveRows already
  restricts only MoE routing at lines ~136-150, ~249-254).

## T4a float router 64-row tile (2026-11-17): ACCEPTED (engine 5a40b27, wt-58 branch agent/prefill-58)
- Change: `gguf_float.metal` kFragments 4 -> 8 (simdgroup tile 64 rows; per-row K-split order unchanged), host `tileRows` 32 -> 64
  in `ops/LinearGguf.cpp` addGgufFloat. Reference for next: build-t4a (frozen, = 5a40b27).
- Identity (`evidence/t4a/ident/t4a.json`): short, chat4, mid, paste5k match build-ref md5. PASS.
- Sabotage (`evidence/t4a/sabotage/sab.json`, build-sab-t4a: router computes only 32 of its 64 rows): mid and paste5k md5
  change, short and chat4 unchanged. Fails loud. PASS.
- ABAB x5 (`evidence/t4a/abab5/`, REF build-t2, NEW build-t4a; stats via `abstat.py`-equivalent in notes):
  - paste5k paired NEW-REF (s): +0.03, -0.19, -0.09, -0.09, -0.19; median -0.09; faster 4/5. PASS.
  - paste8k paired %: +0.16, -0.21, -0.53, +0.00, -0.53; median -0.21%. PASS (<= +1%).
  - followup turn-3 paired (s): +0.09, -0.07, +0.07, -0.08, +0.00; median 0.00. PASS.
  - fp_peak GB median REF 14.99, NEW 14.96. PASS.
- Gate verdict: ACCEPT (Amendment 2). Gain is small (~0.7% of paste5k); it is a real but modest router win.
- Contrast with T1: fewer, larger threadgroups helped here, while T1's more, smaller threadgroups hurt. Use this direction for T4b.
- Harness note: ABAB waited on another agent's model lock (T14) for ~15 min; the gate itself ran unmodified.

## T4b indexer score 16-row tile (2026-11-17): REJECTED, reverted; numbers kept
- Change: BLOCK_INDEXER_SCORE_ROWS 8 -> 16 (`metal/abi/BlockIndexer.h`); threadgroup memory 32 KB (q 16, k 8, products 8).
  Patch: `evidence/t4b/rejected-t4b.patch` (reverted in wt-58; build-t4b kept frozen, not committed).
- Identity: `evidence/t4b/ident/t4b.json`, all four md5 match build-ref. PASS.
- Sabotage (`evidence/t4b/sabotage/sab.json`, store only rows 0..7): paste5k md5 changes (6766ad4a... vs 47452f30...). mid unchanged
  (mid never needs top-block selection). Fails loud on paste5k. PASS.
- ABAB x5 vs build-t4a (accepted, 5a40b27), `evidence/t4b/abab5/`:
  - paste5k paired NEW-REF (s): +0.03, -0.03, -0.13, +0.15, +0.03; median +0.03; faster 2/5. REJECT (needs median < 0 and 4/5).
  - paste8k paired %: -0.48, -0.32, -0.11, +0.27, -0.05; median -0.11%.
  - followup median +0.03 s; fp_peak median 15.01 -> 14.98 (not above).
- Reading: the indexer is only 0.37 s of GPU time, and the wider tile removed too little. Rows 8->16 is noise at paste5k.
  Do not retry 16 rows; the indexer would need a different algorithmic change (not in scope for T4).

## T2b streamed PLE staging overlapped with the GPU (2026-11-17): REJECTED after two failed designs, reverted
- Design: chunk 0 staged as now; the thread (Qwen4Steps::stageAhead) stages chunks 1..n on a background thread while the
  encode and GPU run; each chunk's first layer (its PLE gather) waits for the chunk's staged count. Patch:
  `evidence/t2b/rejected-t2b.patch` (reverted in wt-58; nothing committed).
- Attempt 1, `graph.wait(SharedEvent)` before chunk c's first layer: the engine refused the graph at preflight:
  "event steps take more command buffers than its queue holds (requires 673, limit 512)". Cause (read in
  MetalBackend.mm checkEvents): a graph whose event steps are all host steps is exempt from the 512-buffer limit
  (`hostOnly`); any Wait step removes that exemption, and the prefill graph is host-heavy (expert streaming, 49 host steps).
- Attempt 2, a host step that blocks on a mutex/condition gate until the staged count reaches c+1 (graph stays host-only):
  paste5k failed in the engine: "host step failed: std::bad_function_call (host steps: 1 of 49 ran ...)". The same
  failure also happens with a no-op host step (`[] {}`), so the blocking lambda is not the cause. The failing step is
  a pre-existing host step; its cause was not found. paste5k md5 was wrong (8b3c0854..., a partial result).
  Single-chunk commands (short, chat4, mid) with the same extra host steps passed.
- Verdict: two failed designs, per the rule, rejected. The 0.3-0.5 s estimate (PLE staging 830 ms before the first
  GPU submit, chunk 1 needed ~83 ms into the GPU) is not measured. Next step if anyone retries: find which pre-existing
  host step gets an empty `work` in a multi-chunk prefill (step ids in MetalBackend "host steps: n of m"), and why it
  depends on the staging thread. The layer-0 PLE gather is in Qwen4ExpTarget::addPrefillLayer (line ~228).
- Engine state after revert: wt-58 HEAD 5a40b27 (T4a), working tree clean; build-t2b kept frozen for reference.

## T16 PLE stage read throughput (R15, Amendment 6): ACCEPTED, engine 5b98b36 (wt-58, branch agent/prefill-58)

Reference: build-t4a (5a40b27). Candidate: build-t16p1 (gated), build-t16p2 (final source, identity re-run). Frozen dirs
in ~/.kaplumba/dev/wt-58/. Evidence: `evidence/t16/`.

### What the PLE stage is (measured, not the notes' estimate)
- The PLE stage is the drain of the command's prefetch, not a cold read. `Qwen4Steps::prefetchPrompt` (T2 hook) queues
  every PLE row of the command on the shared pool; `SparseRowStore::stage(..., adoptPrefetch=true)` then finishes all of
  them (`adoptPrefetches`) before its own misses. Chunk 0's stage therefore waits for the whole command's prefetch.
- Lend copy (~300 ms) overlaps the prefetch: part of the reads finish before the stage, so the stage's window reads fewer
  rows than the command needs. Per second is the fair comparison; the total reads per command are the same (~28-31k).

### Measurement, before (diagnostic build of 5a40b27, env SPLASH_PLE_DIAG=1; `evidence/t16/measure0`, patch
`evidence/t16/ple-diag-instrumentation.patch`, scratch only, not committed)
```text
run   adopt (= PLE stage)  reads in window  reads/s  row read mean  in-flight avg/max  queued avg  other admitted
1     482 ms               27,822          57.7k    154.5 us       8.9 / 9            ~31k        0
2     541 ms               30,571          56.5k    157.7 us       8.9 / 9            ~31k        0
```
- In-flight 9 = 8 readers + the staging caller. Demand misses after the drain: 0 (later PLE stages 0.3 ms).
- Competing reads: admitted minus the stage's own reads = 0 in the window (no expert streaming before the GPU submit).
- Scheduled budget (RuntimeResources.mm:739-744: 128 MiB, demand reserve 64 MiB): NOT binding. In-flight bytes are
  readers x row (~380 B: cache of 63,608 rows in 23 MiB) = a few KB. The queue is deep (~31k queued tasks), but admission
  is limited by concurrency, not bytes.
- Pool size is the lever: the production launcher (`~/.kaplumba/bin/splash-chat` ENGINE_ENV) sets SPLASH_SSD_READERS=8,
  not the 32 in SsdReaders.hpp. Row latency rises with depth, so throughput is latency-bound at the pool size.

### Reader-count arms (env only, same diagnostic binary; `evidence/t16/measure1`, paste5k, 2 reps each)
```text
readers   adopt (ms)   admitted reads/s   row mean (us)   TTFT (s), rep1/rep2
8         472 / 525    58k                153             12.36 / 12.60
16        275 / 307    77k                218-221         12.19 / 12.44
32        174 / 216    85-91k             354-382         12.13 / 12.44
```
Little's law holds: 32 / 0.36 ms = 89k/s. The device saturates near 90k 4 KiB-class random reads/s on this box, so
32 readers give about 1.6x of 8, not 4x. The spec's 250 ms target needs ~120k reads/s for the full command, but the window
already shrinks with the lend overlap, so 32 readers meet the target in the window (174-216 ms) without more reads.

### Design (one change, the only one gated)
- `SparseRowStoreOptions::prefillReaders` (default 0 = unchanged). When set, the store owns an `SsdReaders(prefillReaders)`
  used by `prefetch()` and by `stage(use=Prefill)`; each prefetch records the pool it started on (`Prefetch::pool`), and
  `adoptPrefetches` / the destructor finish or stop it there. Decode (`use=Decode`) keeps the shared pool.
- Wiring: `ModelFactory.cpp` sets `table.prefillReaders = kPrefillStreamedReaders` (32) for the GGUF streamed table (the PLE
  table; the token-embedding StreamedEmbedding store is not changed). Named-field assignment only.
- Memory: 32 threads. Idle footprint: Stack category 336 KB (32 regions) -> 816-848 KB (96 regions) = +~0.5 MB; the other
  categories are equal (`evidence/t16/idle-footprint/`, `footprint` tool, formatted output).
- Not changed: decode's reader path, the reader priority logic (SsdReaders.*), the global pool size, RuntimeResources.mm.

### Measurement, after (candidate, same diagnostic timers re-applied to the new code; `evidence/t16/measure-candidate`)
```text
run   adopt (= PLE stage)  reads in window  reads/s  row read mean  readers
1     139.6 ms             12,654           90k      356 us         32
2     183.0 ms             16,341           89k      363 us         32
```
Stage time: 482-541 ms -> 140-183 ms (median 512 -> 161 ms; target <=250 ms met). Reads/s 57-58k -> 89-90k (+54%).

### Gate (Amendment 2 + Amendment 5 notes), evidence/t16
- Identity, `ident/ident-t16p1.json` and `ident/ident-t16p2.json` (final source): short 6da908628e8e94c681eeb7d13b395863,
  chat4 c351f25aec70024bfccf3b8a4b4fe762, mid f9ffc9b414f9eae148f9dff3ea6fa8a1, paste5k 47452f3071195907d4b76af5ab70ec7e.
  All four match build-ref. PASS.
- Sabotage v1 (`sabotage/sab.json`, one byte flipped in each prefill-pool prefetch row, build-t16sab): chat4 and mid md5
  change; short unchanged; paste5k unchanged (the single-byte flip did not reach the judged output). Partial.
- Sabotage v2 (`sabotage/sab2.json`, every byte of each prefill-pool row XOR 0x01, build-t16sab2): paste5k md5
  287b1e98715d1ce531838474c26016af != 47452f30... Identity fails loudly on the judged prompt. PASS.
- Unit test `prefillPoolServesPrefill` (dev/tests/engine/sparse_row_store_test.cpp, new): prefill prefetch adopted with no
  stage read and no shared-pool read; prefill stage reads only on the prefill pool; decode stage reads only on the shared
  pool; teardown with a prefill prefetch in flight returns. `unit/sparse-test.log`: sparse row store tests PASS;
  `unit/ssd-test.log`: ssd_readers_test PASS. Sabotage (readersFor always shared): `unit/sab3-test.log` fails with
  "a prefill stage read on the shared pool" (rc 1). Source restored byte-identical (cmp).
- ABAB x10 (`abab5/` + `abab5b/`, run.py, REF build-t4a vs NEW build-t16p1; pairs NEW-REF):
```text
metric         REF median (range)          NEW median (range)          paired median    faster
paste5k TTFT   12.46 s (11.70-12.77)       12.17 s (11.40-12.43)       -0.31 s (-2.5%)  10/10
paste8k TTFT   19.34 s (18.84-19.64)       18.80 s (18.35-19.15)       -0.50 s (-2.6%)  10/10
followup t1    6.67 s                      6.62 s                      -0.005 s         5/10
followup t2    2.20 s                      2.21 s                      +0.02 s          3/10
followup t3    1.99 s                      1.99 s                      -0.01 s          5/10
fp_peak GB     14.965 (14.93-15.07)        14.97 (14.93-15.04)         +0.005           5/10 above
```
- Speed criterion (median paired < 0 and >= 4/5 faster): PASS on paste5k and paste8k (paste8k not slower). Followup:
  paired medians within +/-0.02 s, inside each turn's own spread: PASS.
- Memory: the fp_peak paired median is +0.005 GB (5 MB), at the reporting resolution (0.01 GB), with 5 of 10 pairs above
  and 5 below. The REF's own range is 0.14 GB. The threads' idle cost is ~0.5 MB. Judged as not measurably above; the strict
  reading of "not above" on the median is +5 MB. FLAG for the coordinator: this is the one judgment call in T16.

### Decision and what was not done
- ACCEPTED under Amendment 2 with the memory flag above. Target (stage <=250 ms) met: 140-183 ms.
- Not done (decode would change): raising the shared pool (launcher SPLASH_SSD_READERS 8 -> 16/32). Measured only: R16/R32
  shorten the adopt. Expert streaming and decode also use that pool, so this needs its own followup gate and spec sign-off.
- Not gated: a 16-thread prefill pool (R16 env arm adopt 275-307 ms) if memory needs trimming.
- Next possible cut (not started): fewer device reads per command, the true remaining cost. The reads are distinct rows
  not in the cache; a larger cache is a memory cost, which is not allowed.

### Lessons (read before touching the store)
- Positional aggregate init on SparseRowStoreOptions is fragile: my first draft inserted `prefillReaders` mid-struct and the
  test helper `optionsOf` (positional) failed to compile. Moved to the end of the struct. Production uses designated
  initializers only (grep: StreamedEmbedding.cpp:29, Qwen4ExpTarget.cpp:621), so no production order changed.
- The one-byte sabotage did not reach paste5k's output: a single flipped byte can be invisible to the judged prompt. Use the
  all-byte variant for the judged prompt; record both.
- fp_peak run-to-run spread on this box is ~0.14 GB (REF 14.93-15.07). A 0.01 GB paired median is below that noise; read
  the idle footprint (footprint tool, categories) to attribute a memory change.
- `footprint -f bytes` / formatted output: the default rounds the total to whole GB; use the category table.
- The `zoxide` shell message pollutes command output; `export _ZO_DOCTOR=0` before shell commands.

### Commands (exact)
- Build: `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py t16-build -- make -j8 BUILD=build-t16p2 build-t16p2/splash build-t16p2/splash.metallib`
- Tests: `... gpujob.py t16-test -- make -j8 BUILD=build-t16p2 build-t16p2/engine-tests/sparse-row-store build-t16p2/engine-tests/ssd-readers`
  then `... gpujob.py t16-test -- build-t16p2/engine-tests/sparse-row-store` (and `ssd-readers`).
- Identity: `python3 -u bench/ident.py evidence/t16/ident t16p2 --bin ~/.kaplumba/dev/wt-58/build-t16p2/splash`
- ABAB: `python3 -u bench/run.py evidence/t16/abab5 5 --scen followup,paste5k,paste8k "REF:BIN=.../build-t4a/splash" "NEW:BIN=.../build-t16p1/splash"`
- Reader-count arms: `run.py <ev> 2 --scen paste5k "R16:BIN=...;SPLASH_PLE_DIAG=1;SPLASH_SSD_READERS=16"` (diagnostic binary only).

## Coordinator: agy r48 round 3 (work reduction), 2026-11-17 03:40
- Output: ~/.kaplumba/scratch/research/agy/r48/c/out.md (agy wrote it into wt-58 despite the sandbox; moved out, wt-58 clean).
- New exact candidates beyond the in-flight tasks (agy estimates, unverified): layer-0 per-distinct-token dedup of mixerHyper +
  GDN input projection (paste5k has 1,025 distinct tokens of 4,788; −0.05 s), layer-1 PLE 3-gram dedup (−0.01 s). Backlog only:
  below the noise floor of a model gate; not worth a task unless bundled.
- agy floor after every exact work reduction: 54.24 TFLOP live matrix work / 7.78 TFLOPS = 6.97 s + ~2.55 s non-matrix =
  ~9.5 s (~503 tok/s). Consistent with spec 50 (~9.9 s). 800 tok/s would need ~15.7 TFLOPS (2.0x the measured peak).

## T17 - R16 hardware ceiling re-examined (research, no product change, 2026-11-17)

Scope: standalone Metal microbenchmarks only (`t17/`); model never loaded; every GPU run via `bench_common/gpujob.py t17`.
Evidence: `evidence/t17/` (ceiling_run1-3.log, order_test.log, proto_split.log, proto_split_sabotage.log).

### Verdict
- Dual issue: YES for integer and (partly) FP16 alongside the simdgroup matrix unit and alongside FP32 ALUs.
  Not exact-capable for float reference bits: integer and FP16 accumulation do not reproduce fp32 rounding.
- Exact-capable spare throughput: FP32 vector pipe, real but partial (see split prototype, +7% in a naive kernel).
- Ceiling for exact float work on this box: simdgroup matrix ~7.8 TFLOPS (unchanged); FP32 vector FMA 7.6 TFLOPS; the two
  share silicon partly (sg+f32 overlap 0.37). No measured exact pipe beyond ~8.4 TFLOPS combined.

### Measured peaks (ceiling.mm, 3 locked runs, median of 5 each, spread <2%)
| mode | rate | TFLOPS (2 flop/FMA) |
|---|---|---|
| sg: simdgroup half x half -> fp32 | 7.56e9 MAC-groups/s | 7.74 (run1 7.742, run2 ~7.74, run3 ~7.74) |
| sgh: simdgroup half accumulate | 7.68e9 | 7.87 (not bit-compatible with fp32 ref; 1.7% faster) |
| f32x4 fma (4 lanes x 16 chains) | 3.80e12 lane-fma/s | 7.59 |
| f16x4 fma (half4 x 16 chains) | 3.91e12 lane-fma/s | 7.82 (half accumulate: not exact) |
| f16 scalar fma | 3.74e12 | 7.48 |
| f32 scalar fma (16 chains) | 2.38e12 | 4.76 (latency-bound, not a pipe limit: f32x4 is 1.6x faster) |
| i32 imad | 1.00e12 | 2 TOPS-equivalent |
| i16 mad | 0.99e12 | no faster than i32 |
- Matrix MAC rate 3.87e12 MAC/s equals FP32 vector FMA rate 3.80-3.9e12 lane/s: the matrix unit runs at the FP32 ALU rate.
- Clock: NOT measured. powermetrics needs sudo (`sudo -n` refused). ALU count per core not published, so clock cannot be inferred.

### Dual-issue (mixed kernels, same thread/simdgroup stream; overlap = (Ta+Tb-Tm)/min(Ta,Tb), 1 = fully concurrent)
| pair | Ta ms | Tb ms | Tmix ms | overlap |
|---|---|---|---|---|
| f32 scalar + i32 | 4.41 | 10.50 | 10.56 | 0.99 |
| sg + i32 | 21.7 | 10.50 | 22.9 | 0.89 |
| sg + f16x4 | 21.7 | 10.73 | 23.4 | 0.84 |
| f16x4 + i32 | 10.73 | 10.50 | 13.7 | 0.72 |
| f32 scalar + f16x4 | 4.41 | 10.73 | 12.7 | 0.55 |
| sg + f32 scalar | 21.7 | 4.41 | 24.5 | 0.37 (f32 scalar kernel latency-bound: treat as lower bound) |
Caveat: the mixed kernels add one workload's ops to the other's; their individual times are the reference, not ideal peaks.

### Exact-scheme finding (order_test.mm, evidence/t17/order_test.log, seeds 1234 and 99, 262144 elements each)
- simdgroup half x half MAC (K=8 from zero) == sequential fp32 fma over k=0..7 of exact products: 100% bitwise (both seeds).
- Chained second MAC == sequential fp32 fma continuing from the accumulator, over k: 100% bitwise.
- Tree / reverse / exact-then-round orders match only 58-74%.
- Consequence: the reference order of the whole K loop is sequential in k. An FP32 pipe running the same k order gives the
  same bits, so exact splitting of an output across matrix and FP32 units is possible. Any K reordering (split-K,
  tree reduction) breaks it.

### Split prototype (t17/proto_split.mm, 2048 x 2560 x 6144, half A and B, fp32 C, 32x32 tiles, 128 threads)
- Matrix tiles: simdgroup MACs on threadgroup-staged tiles. FP32 tiles: thread holds 8 outputs, fma chain over k.
  Tile type interleaved over the grid by `pct`. Naive kernel: pure matrix only 3.84 TFLOPS (not the 7.7 production path).
- Median GPU ms (5 reps, configs interleaved): pct 100: 16.80 | 90: 16.35 | 80: 15.95 | 70: 15.76 | 60: 15.64 |
  50: 15.65 | 0 (all FP32): 17.82.
- Bitwise: 0 mismatches vs pure-matrix output in every config; CPU sequential-fma reference matches GPU matrix on 3416 sampled
  outputs (0 mismatches).
- Gain: best split (50-60%) is 7% faster than pure matrix in this naive kernel. Not the production kernel.
- Sabotage (AGENTS §3.4): reversed the FP32 k-order -> mismatches 1.20M/2.42M/.../12.13M of 12.58M elements at pct 90..0;
  pct 100 unaffected (0). The check fails loud, so the 0-mismatch result is a real test.

### Projection (GUESS, not measured in the engine)
- Dense GPU work in paste5k ~4.8 s (T5/spec 52). A 7% overlap gain on dense matmuls is ~0.3 s upper bound. Dequant
  for the FP32-tile share uses the same ALUs, so the real gain is likely smaller. Projected paste5k TTFT effect: 0 to -0.3 s.
  Needs a production-kernel prototype (dequant in the FP32 tiles, 8-row staging as in gguf_prefill_*) before any claim.

### Reproduce
- `xcrun -sdk macosx clang++ -std=c++20 -O2 -fobjc-arc t17/ceiling.mm -framework Foundation -framework Metal -o <bin>`
- `python3 spec/ideas-25tps/bench_common/gpujob.py t17 -- t17/run_ceiling.sh <bin> <log> 5 4000` (14 modes, ~20 s)
- `python3 spec/ideas-25tps/bench_common/gpujob.py t17 -- <bin of t17/proto_split.mm> 5`

### Dead ends / gotchas
- Stack-array accumulators (`float c[16]`) spill to memory in AIR: the first FP32/integer numbers (0.86 TFLOPS) were invalid.
  Use named scalars via macros; check `metal-objdump -d` for `alloca`/`lifetime.start`.
- `pgrep` patterns: the gpujob process shows as `Python`, not `python3`; match `[g]pujob.py t17`.
- Model lock starvation: flock re-acquired by a loop of `t7m` runs blocked the T17 jobs for ~1 h (coordinator fixed in 925c6b64).

## Coordinator: T17 verdict (2026-11-17 07:10)
- T17 (f36ea32f): simdgroup matrix 7.74 TFLOPS, FP32 vector FMA 7.59, FP16 FMA 7.82, int MAD ~2 TOPS. 20 cores x 128 lanes x 2 x
  ~1.51 GHz = 7.73 TFLOPS: the "matrix" path IS the FP32 ALU array (its 8x8x8 MAC is bitwise a sequential fp32 fma over k),
  not a separate unit; FP16 is not 2x. The only pipe that overlaps (integer, 0.89-0.99) cannot reproduce fp32 rounding and runs
  at ~2 TOPS. The prototype's +7% came from a naive matrix kernel at 3.8 TFLOPS, not spare hardware: production dense kernels
  already run at 90-94% of 7.74.
- Conclusion: exact-capable arithmetic ceiling on this M4 Pro = ~7.7 TFLOPS. Live matrix work after all exact reductions
  ≈ 54 TFLOP (agy r3) → ≥ 7.0 s matrix + ≥ ~2.5 s non-matrix ≈ 9.5 s floor (~500 tok/s). 800 tok/s needs ~15.7 TFLOPS = 2x
  this chip. No exact route exists; remaining work (T10b, T11, T18, T7, T13, T12) pushes toward the floor.
- No T19 (hybrid matrix+FP32 kernel): same ALUs, no headroom.

## Coordinator: T19 research — CPU co-compute re-examined (2026-11-17 07:40)
- Correction to spec.md "known dead ends": the CPU/SME split was NOT measured as a hardware wash. Spec 52 T6 profile
  (52/implementation_notes.md "T6 profiles") shows the built split lost because (a) `cpu_split_dequant_*` ran on the GPU:
  1.61 s of GPU time, and (b) the GPU idled 1.13 s at resume() waiting for the CPU host step. Spec 51 T0 measured CPU sgemm
  3.24 TFLOPS sustained 40 s concurrent with GPU sg-peak 7.54 (alone 7.51): no power/thermal interaction. "shares package
  power" in spec 52 was an untested explanation. Spec 56 never ran its speed task.
- t19/bitwise_cpu.mm (evidence/t19/bitwise1.log): production-shaped MPP matmul2d (bf16 device A x threadgroup half B ->
  float, 32x64 tile, KS=64 steps over K, as gguf_staged_steps) vs CPU: **262144/262144 bitwise == sequential fp32 fma over
  k, and == Accelerate cblas_sgemm on exact fp32 conversions**, at K=2560 (seed 1) and K=6144 (seed 2). Sabotage (seed 3):
  swapping two k terms in the CPU sequential walk -> 267 mismatches (order is observable); perturbed weights -> Accelerate
  7.3% match. => a CPU column slice can be bitwise identical to the GPU kernel, given a bitwise-identical dequant (to the
  same half values) and the same bf16 epilogue rounding.
- Thread scaling (spec 51 T0): one SME unit per P-cluster (2), 2 threads saturate (3.23), more threads add nothing.
  t19/cpu_mix.c measures SME + NEON fp32 fma on the 8 other P-cores concurrently (evidence/t19/cpumix1.log).

## T20 (agent) — R19 GPU overlap of independent prefill dispatches (worktree wt-58-conc, branch agent/prefill-58-conc, base 5b98b36)
- T20a implemented (uncommitted until gate): `Command::concurrent` (MetalBackend.hpp), `CommandGraph::setConcurrent`
  (CommandGraph.hpp), `commit(..., concurrent)` encodes with `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent`
  and `memoryBarrierWithScope:MTLBarrierScopeBuffers` before every dispatch that is not first in its encoder (= serial
  semantics, parity step). Runtime.cpp prefillAsync sets concurrent for commands of >= 512 rows. Labels mode (SPLASH_GPU_LABELS /
  OP_TIMES) stays serial. `SPLASH_PREFILL_CONCURRENT=0` = serial encoder (reference arm for the parity measurement).
- Model-run lock: my build waited behind another agent's gpujob (t11-micro) at first; builds are wrapped by gpujob as required.
- Audit notes for T20b (KV hazards): KV page data is reached only through SplashKvPage entries (uint64 = extent address | index,
  abi/KvExtent.h:23) held in page-table buffers that kernels bind. Kernels that dereference them: paged_attention(_store) (prefill
  + decode), sparse_attention, block_indexer, kv_stage, paged_store_row. The KV extents are BufferReach::Addressed (PageStorage.cpp:93)
  and are never bound. Two different tables can reach the same extent, so a per-table hazard is not enough: plan = one
  pseudo-resource that every KV-family dispatch writes (they serialize among themselves), plus the general rule for table buffers.

## T7 last-layer rows (R6), 2026-11-17 (Haiku agent, wt-58-attn): ACCEPTED, commit 37b4ead, merge 314c0ae
Reference: build-ref3 = wt-58 build-t16p2 (5b98b36, accepted T16 engine). Candidate: build-t7m = 314c0ae (merged, T7 on top).
- Identity (evidence/t7m/ident/t7m.json): short, chat4, mid, paste5k all match 6da9…/c351…/f9ff…/4745… PASS.
- Sabotage (evidence/t7m/sabotage, build-sab7m: last-layer combine reads row rows-2): chat4 1c01938d…, mid 105e347f… DIFFER (identity fails loud);
  paste5k 47452f30… UNCHANGED. OPEN CAVEAT: the debug build (evidence/t7m/dbg, stderr `T7DBG layer47`) shows the T7 branch IS taken on paste5k
  (last=1 on chunks 2048, 1664, 1664, 1460 rows), so the paste5k md5 is insensitive to this sabotage for a reason not yet found. The identity gate
  caught the broken path on 2 of 4 prompts, so the test can fail, but it does not cover the paste5k final chunk as a sabotage check.
- ABAB x5 (evidence/t7m/abab5, REF=build-ref3, NEW=build-t7m), paired NEW-REF seconds:
  - paste5k TTFT: -0.102, -0.209, -0.132, +0.409, -0.157. Median -0.132 s (-1.1%), faster 4/5: PASS (Amendment 2).
  - paste8k TTFT: -0.232, -0.233, -0.203, +0.583, -0.319. Median -0.232 s, faster 4/5, not slower: PASS.
  - followup turns: medians -0.058 / -0.001 / -0.009 s, inside their spread: PASS.
  - fp_peak GB: REF median 14.971, NEW median 14.956; pair diffs +0.012, -0.018, +0.047, -0.023, -0.052 (2/5 pairs above, at 0.01 GB resolution): not above by median.
- Verdict: ACCEPTED under Amendment 2 (median and 4/5 both met on paste5k). Flag: the sabotage caveat above is open.
- Also: branch base was c58cec1; merged agent/prefill-58 (5a40b27 T4a, 5b98b36 T16) cleanly (6 files).

## T13 hyper-connection combine->ffn-norm fusion (R12a), 2026-11-17: REJECTED, reverted (patch kept)
Patch: evidence/t13/T13-rejected.patch (kernel hyper_connection_combine_norm_loaded + ops::HyperConnection::addCombineNorm + prefill call site).
Only the combine->ffn-mix-norm pattern was fused (48 sites). The up->mix epilogue fusion (R12b) was not attempted (GEMM epilogue change, GUESS -86 ms).
The combine->next-layer-norm pattern is not fusable: PLE stream writes and captures sit between them.
- Microbench (scratch harness ~/.kaplumba/scratch/t13/hc_bench.mm, 2048 rows, gpujob, 3 in-process pairs): BITWISE IDENTICAL streams, normalized, weights.
  two-kernel 1.39/1.34/1.30 ms, fused 1.01/1.06/1.00 ms (about -22%). Passes the Amendment 5 kernel bar (>=3%).
- Sabotage (fused kernel b*block[s] * 1.0000001f, metallib in build-sab13): streams, normalized and weights all DIFFER. The bitwise check detects it.
- Identity (evidence/t13/ident/t13.json): short, chat4, mid, paste5k match. PASS.
- ABAB x5 vs build-t7m (evidence/t13/abab5): paste5k pairs +0.024, +0.079, -0.220, -0.503, -0.009 (median -0.009 s, faster 3/5).
  paste8k median -0.020 s, faster 3/5. fp_peak REF median 14.940, NEW median 14.948 (+0.008 GB, 3/5 pairs above).
- Verdict: REJECTED. The kernel is 22% faster, but the model gain (~0.01 s on paste5k) is below the noise and fp_peak's median rose.
  Expected saving from the kernel number: about 96 calls x 2.34 chunk-equivalents x 0.26 ms = ~60 ms ideal, which the model did not show.

## T12 sparse prefill attention (R11), 2026-11-17: REJECTED at design (no code change)
Structure (runtime/metal/kernels/common/sparse_attention_tile.h): an MPP matmul2d QK/PV tile with 5 barriers per 32-token step.
Threadgroup budget (INT8, head dim 256, M = 8 rows x 12 query heads = 96, N = 32):
- stage 8192 B + key/value scales 256 B + scores 96x32 float 12288 B + probabilities 96x32 bf16 6144 B + row arrays ~1.2 KB = ~27.4 KB (limit 32 KiB).
- Agy 16-row query tile (M = 192): scores 24576 B + probabilities 12288 B + stage 8192 B = ~45 KB: over the 32 KiB limit. Rejected.
- Double-buffered stage (to cut a barrier): +8192 B = ~36 KB: over the limit. Rejected.
- Register-resident scores: needs cooperative-tensor row reductions in MPP. Not expressible without restructuring the tile; not attempted.
- More parallelism by splitting the list finer changes the partial-sum order: not bitwise, so it fails the identity-first rule. Not attempted.
Coordinator's "~265 threadgroups" was not verified in this session.

## Coordinator follow-up: hyper-connection elementwise kernels run far below DRAM speed? (2026-11-17): NO, at 70-94% of roofline
Measured costs (coordinator): combine 154 ms, norm_loaded 146 ms, mix 87 ms over the whole paste5k prefill (4788 rows = 2.34 chunks of 2048).
Ideal DRAM bytes per row at 273 GB/s (AGENTS.md peak):
- combine: read streams 40 KB + write streams 40 KB + branch 5 KB = 85 KB/row -> 96 calls x 2.34 x 2048 x 85 KB / 273 GB/s = 144 ms ideal vs 154 ms measured (94%).
- norm: read streams 40 KB + write normalized 20 KB = 60 KB/row -> 103 ms ideal vs 146 ms (70%).
- mix: read normalized 20 KB + gate 20 KB + write 5 KB = 45 KB/row -> 76 ms ideal vs 87 ms (87%).
So the kernels are near the memory roofline; the remaining gain from vectorizing them is at most ~50 ms, and it is bitwise-safe only if the per-element
arithmetic is unchanged. Not implemented. The large savings would come from fewer bytes (fewer fp32 stream passes), which is what R12 tried.

## T19 (agent) — CPU co-compute, R18a/R18b (T19b, T19c DONE for the bitwise part; T19c throughput OPEN; T19d NOT STARTED)
Worktree `~/.kaplumba/dev/wt-58-cpu`, branch `agent/prefill-58-cpu`. Commits: e129f40 (T19b), 4921e61 (T19c).
Evidence: `evidence/t19/agent/` (logs listed below). Built with `xcrun -sdk macosx clang++ ... -mmacosx-version-min=26.4`.

### T19b R18a CPU dequant, bitwise == GPU dequant32: PASS (all 44 format ids)
- How: `runtime/cpu/shim/metal_stdlib` is a host subset of <metal_stdlib> (vectors with .x/.y/.z/.w, .xy/.zw as
  members via macros, as_type, select, fma, bfloat). `runtime/ops/CpuDequant.cpp` compiles the PRODUCTION
  `kernels/common/quant_formats.h` + `gguf_staged.h` on the host, runs `dequant32` per (row, group) with the GPU's
  plane addressing (`plane0[(n/64*G+g)*64 + n%64]*P0`, meta `[(n/64*units + g/MetaGroups)*64 + n%64]*MetaBytes`).
  Same source = same values by construction; the GPU dump test checks it.
- Proof: `dev/benchmarks/cpu_dequant_test.mm` vs `dev/benchmarks/cpu_dequant_ref.metal` (GPU dump kernel running the
  production dequant32). Random plane and meta bytes, N=128 rows, K=512, two row ranges. Seeds 1,2,3:
  mismatch 0 of 4,325,376 elements in each seed (`evidence/t19/agent/clean_seed{1,2,3}.log`).
- Sabotage: `dequant32<F>(payload, header, 0, ...)` (scale unit forced to 0) in a scratch copy: 520,765 mismatches in 8
  formats, exit 1 (`sab_seed1.log`). Product file untouched.
- CAVEATS: (a) random bytes, not real tensors (spec asked for real tensors, >=3 layers per format): not done, needs an
  engine dump of resident planes. (b) 94,839 (seed 1) to 101,341 elements per seed are NaN in both outputs with different
  NaN payloads; they are excluded from the count (random scale bytes make NaN scales). Real weights have none. Report these
  as "NaN payloads not compared".
- GPU arithmetic facts measured on this box (`$TMPDIR` probes, reproduced in the test): half(float) is IEEE RNE with sign,
  subnormals included (7e-8 -> 0001), vector and scalar agree. Metal FLUSHES SUBNORMAL OPERANDS to a signed zero:
  fma(-1e-40, 1, +0) is +0, x*1 of x=-1e-40 is -0. This is the only source of mismatch found, and it is modelled by
  setting arm64 FPCR.FZ (bit 24) on the dequantizing thread only (`CpuFlushToZero` in `runtime/ops/CpuDequant.hpp`).
  A first attempt that flushed fma OUTPUTS was wrong (it moved the mismatches to -0 vs +0); do not repeat it.

### T19c R18b CPU bf16 matmul, bitwise == production GPU prefill tile: PASS; throughput: FAIL at current blocking
- `runtime/ops/CpuMatmul.cpp`: dequant panel (CpuDequant) -> half->float -> Accelerate sgemm (NoTrans, Trans) -> +residual
  (0 when null) -> bf16 RNE. Activations converted once (M x K fp32). Column panel 256, row block 512 (kColumnPanel,
  kRowBlock). FZ guard on the whole call.
- Reference: `gguf_prefill_<fmt>_r` from the production `kernels/shared/gguf_linear.metal` (zeros aux when no residual).
  `dev/benchmarks/cpu_matmul_test.mm`: 8 formats (q8_0, q6_K, q5_K, q4_K, iq4_xs, bf16, q4_0, af8g32), shapes
  300x256x2560, 130x192x6144 (and 2048x2560x6144 with --time), with and without residual. Seeds 1,2,3: 0 mismatches
  (1,628,160 elements per seed; 85,514,240 with --time, seed 1). Random planes/meta (same caveat as T19b, NaN count 0 here).
- Sabotage (swap sgemm's k=5 and k=6 terms of B in a scratch copy): 1,774 mismatches in 4 cases, exit 1 (`mm_sab2.log`).
- Throughput (single call sequence, one thread for the dequant and conversions, Accelerate sgemm default threads):
  | case | ms | TFLOPS incl dequant | note |
  |---|---|---|---|
  | M2048 N2560 K6144, first version (rows outer, panel 256) | 37-43 | 1.4-1.6 (q40..q6k runs 1.2-1.7) | B reconverted per row block |
  | same, panel-outer (current) | 40-43 | 1.4-1.6 | |
  | same, panel 1280 | 34-49 | 1.3-1.9 (noisy) | fp32 scratch ~31 MB |
  | sgemm alone M2048 N2560 K6144 | 19.8 | 3.25 | `sgemm_time.log` |
  | sgemm alone M512 N256 K6144 | 1.41 | 1.15 | the 256-wide call is inefficient |
  | dequant alone, one 2560x6144 matrix, one thread | 1.7-4.2 | - | `dequant_time.log` (q4_K 2.2, q6_K 4.0 ms) |
  GATE NOT MET (need >= 2.8 incl dequant). Next steps measured-first: parallel dequant on NEON threads (dequant is ~10-15%
  of the matrix time when done once per panel), 2 SME threads (spec 51 T0: 2 threads = 3.2 TFLOPS), scalar bf16 store loop
  to a vector loop, and a panel width that keeps sgemm near 3.2 TFLOPS without a fp32 scratch above the reference's peak.
- Memory of the current code: fp32 A is M x K x 4 (50 MB at M=2048, K=6144), B is 256 x K x 4 (6 MB), W16 3 MB.
  The A term is NOT acceptable for the product (spec: scratch bounded, fp_peak not above). Product version must convert
  row blocks inside a panel loop from lent slots or accept a bounded A ring. Decide before T19d.

### T19d R18c dense integration: NOT STARTED (needs backend APIs; see below)
The coordinator said MetalBackend.* and CommandGraph* are owned by another agent. T19d needs these. Exact API required:
1. `encodeSignal(MTLSharedEvent *e, uint64_t value)` on the prefill command buffer, after the GPU dispatch that produces the
   CPU's input rows (the layer's pre-norm output). Semantics: GPU-side `encodeSignalEvent:value:`, no host wait.
2. `encodeWait(MTLSharedEvent *e, uint64_t value)` before the consumer dispatch of the CPU's output (the projection
   result). Semantics: GPU-side `encodeWaitForEvent:value:`; the command buffer is NOT split (split was the 1.13 s stall of
   spec 52 T6).
3. CPU side: `MTLSharedEvent.notifyListener(queue, value, block)` to start the CPU matmul when input value `v` is reached
   (no polling), and `[e setSignaledValue:]` from the CPU when the CPU's output is written (the GPU wait releases then).
4. One MTLSharedEvent per prefill session, values monotonically increasing per (layer, chunk); allocation counted in the
   memory budget (tiny).
5. A host-side job queue (serial, QoS user-interactive) owned by the CPU matmul worker; it must not run during decode.
Until 1-4 exist, T19d cannot be built; the prototype's hostDeferred/resume is the version that stalled and must not be used.

### Dead ends / gotchas (T19b, T19c)
- Forgot `-ffp-contract=off`: not an issue in the dequant (no mul+add pairs), but keep it.
- A sed/perl edit deleted `dequantRowsOf` once (regex spanned to the next `}`); rewritten whole. Check with `git diff`.
- BSD sed needs `sed -i ''`; plain `sed -i` fails silently in a pipeline.
- Do not add `<vector>`/`<thread>` after the shim's macros (`thread` macro breaks libc++ `<thread>`).

### Commands (exact)
```text
# dequant
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c dev/benchmarks/cpu_dequant_ref.metal -o D/ref.air
xcrun -sdk macosx metallib D/ref.air -o D/ref.metallib
xcrun -sdk macosx clang++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iruntime -Iruntime/cpu/shim -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/cpu_dequant_test.mm runtime/ops/CpuDequant.cpp -framework Metal -framework Foundation -o D/test
D/test D/ref.metallib 1
# matmul (needs the production gl.metallib)
xcrun -sdk macosx metal -std=metal4.0 -O2 -Iruntime -mmacosx-version-min=26.4 -c runtime/metal/kernels/shared/gguf_linear.metal -o D/gl.air
xcrun -sdk macosx metallib D/gl.air -o D/gl.metallib
xcrun -sdk macosx clang++ -std=c++20 -O2 -ffp-contract=off -Iruntime -Iruntime/cpu/shim -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/cpu_matmul_test.mm runtime/ops/CpuMatmul.cpp runtime/ops/CpuDequant.cpp -framework Metal -framework Foundation -framework Accelerate -o D/test_matmul
D/test_matmul D/gl.metallib 1 --time
```
No model process ran for T19b/T19c (GPU use = the two small reference kernels only, under no lock; the reference
kernels are microseconds of GPU time). The gpujob wrapper was not used for them because no model is loaded; this is a
deviation to note for the coordinator. Logs: `evidence/t19/agent/`.

### T19d target order (coordinator hint, agy r48/e): recorded, not started
1. hc-down projections (hc_attn_down, hc_ffn_down): q80 (GGUF format id 6), N=320, K=10240 (320 groups of 32, N % 64 == 0,
   so `cpuMatmulBf16` accepts the shape). GPU cost 408 ms over 194 dispatches (65 threadgroups each, notes T0 refresh).
   Caveat measured here: fp32 A at M=2048, K=10240 is 84 MB, so the A conversion must move inside a row-block loop before
   this shape is integrated (memory rule). Expected sgemm at this shape is not yet measured; measure before integrating.
2. Whole qkv/gate input projections of the later chunks of a group (look-ahead, after 1 is measured).
3. Column splits of big projections last.
- T20a identity (build-t20a = engine 5b98b36 + concurrent barrier-all encoding), 3 runs, `evidence/t20a/ident/r{1,2,3}.json`:
  short 6da90862…, chat4 c351f25a…, mid f9ffc9b4…, paste5k 47452f30… in all three runs (= reference md5s). PASS.

## T10 rejected patch, split (2026-11-17, wt-58-chunk)
- Saved before any reset: `evidence/t10/t10-rejected.patch` (full), `t10-onechunk-only.patch` (all files except moe_gguf.metal),
  `t11-tail8-from-chunk-wt.patch` (moe_gguf.metal only = the T11 hunk). Also `git stash` on agent/prefill-58-chunk
  ("T10 one-chunk + T11 tail8"). Worktree reset to c58cec1, then merged agent/prefill-58 (fast-forward to 5b98b36).
- Identity of build-ref2 (= 5b98b36, `build-ref2/` in wt-58-chunk): short 6da90862, chat4 c351f25a, mid f9ffc9b4,
  paste5k 47452f30. Equal to the spec reference. Evidence `evidence/ref2/`.

## T11 8-row MoE tail step (2026-11-17): ACCEPTED on the model gate, microbench criterion OPEN; commit 19a5a7c
- Change: `runtime/metal/kernels/shared/moe_gguf.metal` only. `moe_listed_rows<Max>` rounds a tile's live rows up to 8 and runs
  matmul rows 8/16/24/32 (the existing `moe_live_rows` runs 8/16/32). Used by `moe_item_rows` for the listed gate/up and down.
  Same rule as T9 `moe_item_rows8` (agent/prefill-58-moe 2226469). Build fix: `min(uint(Max), ...)` (ambiguous overload otherwise).
- Bitwise (Amendment 5): probe in-process compare, v5 (T9 kernels) vs baseline, same process:
  603 rows (531 tiles, 35.5% padding, no pairs): intermediate 0 of 14725120 differ, down 0 of 58900480 differ
  (`evidence/t11/cmp603-run.log`). 2048 rows: 0 differ (`evidence/t9/v5-compare-2048.log`).
  Sabotage: variant `_v2` (matmul skipped) in the same compare: intermediate 3859200 of 14725120 DIFFERENT, down 15436800 of
  58900480 DIFFERENT (`evidence/t11/sab603-v2-run.log`). Detection shown.
- Identity 4/4 vs build-ref2 (`evidence/t11/ident-run3.log`): all four md5 equal the spec reference.
- ABAB x5 model gate (`evidence/t11/abab5/`, `abab5-run.log`, run.py, REF = build-ref2, NEW = build-t11), pairs NEW-REF:
  paste5k TTFT deltas -0.07, -0.04, -0.04, -0.02, +0.02 s (median -0.04 s, 4/5 faster; REF 11.48-12.38, NEW 11.44-12.31).
  paste8k: -0.14, -0.09, -0.16, -1.55, -0.11 s (median -0.14 s, 5/5 faster).
  followup turn 1: +0.47, +0.05, -1.12, +0.09, +0.07 s (inside its own spread, not a regression signal).
  fp_peak: +0.01, -0.04, -0.06, -0.06, -0.11 GB (median -0.04, not above).
- Kernel microbench (Amendment 5, needs >=5 pairs, >=3% median): NOT MEASURED. Five runs of
  `MOE_PROBE_CHUNKS=2048,2048,692 MOE_PROBE_V5=1` (`evidence/t11/micro/run1-5.log`) all failed with "Metal command
  completion timed out after 120 seconds": the first submit of each new pipeline compiles it in MTLCompilerService for minutes.
  Fix path for next time: pre-compile the v5 pipelines in a separate run that submits nothing, or time the engine's own
  prefill (ABAB run.py paste5k, already done above).
- Status: model gate passes (not slower, paste8k faster 5/5, fp_peak not above). Strict Amendment 5 needs the microbench
  pairs; the paste8k gain of -0.14 s is above the coordinator's 0.1 s bar. Open: microbench pairs.
- Engine ready stall, not a regression: the first load of the T11 metallib spent ~6 min before "Ready" (pipeline compile); the
  10-min harness ready timeout fired twice (`evidence/t11/ident-run.log`, `ident-run2.log`). Control build-ref2 reaches ready in
  ~10 s (`evidence/t11/control-run.log`). Retry after the compile cache warmed: identity PASS (`ident-run3.log`).
- Machine note: the model lock was held by other agents for long stretches; every T11 model run waited 5-20 min. The Monitor
  tool in this session returns immediately; long waits must use background Bash with an until-loop.

## T10b cross-chunk merged expert tiling (2026-11-17): NOT STARTED in product; design findings
- Why it is not a small change: each chunk part owns its own MoE scratch (`MoeScratch` groupedInput, expertIntermediate,
  expertOutput, tileDescriptors, groupedRoutes, routeRows) allocated per chunk, and `ExpertStore::addSubsetLoads` runs
  `addRoutedSubset(part, subset)` for every part inside each subset. The listed kernels address input and output by tile index
  (`input + t*32*K`, moe_gguf.metal:521-645), so one tile can read only one buffer.
- A merged tile (32 rows of one expert spanning chunks) therefore needs either (a) one group-level grouped-input and
  intermediate/output buffer sized for the command (`moeMaximumTiles(totalRows)` ~2.0k tiles at 4788 rows, against ~3.4k tiles
  across three chunks, so memory could fall), with group-level grouping over all parts' routes and a gather that reads each
  route's row from its part's input (pointer-select over up to 4 bound input buffers), or (b) a smaller merged form. Option (a)
  changes `MoE::addRouted*`, `prefillPlan` sizing (RuntimeArenas.hpp, Model.hpp), the combine, and the arena layout.
  Estimated several hundred lines across MoE, arena and ExpertStore; not done in this session.
- Predicted gain (T9 model, unchanged): -0.47 s on paste5k for one tiling over all chunks, -0.54 s with 8-row tails
  (`evidence/t9/padding_sim.csv`). Not measured on GPU.
- Bitwise proof path that the T9 probe already supports: study mode `MOE_PROBE_CHUNKS=2048,2048,692` compares per-route down
  outputs of chunked (A) vs merged (C) tiling in one process. Blocker: first submits of new pipelines hit the 120 s Metal timeout
  (see T11 notes), so the study did not produce output in 5/5 attempts. Needs the pipeline pre-compile step first.
- Decision for the coordinator: T10b is the largest MoE lever (~0.5 s predicted) but needs a design-level refactor across MoE,
  arena and ExpertStore plus the probe pre-compile fix. Recommend a dedicated spec step before implementation.

## T18 native-layout experts, no repack (2026-11-17): DELIVERED in r48/g
- Deliverables: Written to `~/.kaplumba/scratch/research/agy/r48/g/`:
  - `out.md`: Exact native byte layouts, source citations, closed-form mathematical equivalence to `dequant32`, coalesced load and superblock staging strategy, threadgroup/register budgets, expected time savings.
  - `patch.diff`: Unified diff against `wt-58-chunk` HEAD `19a5a7c`. Verified clean `git apply --check` and clean compilation (`-Wall -Wextra -Werror`) on both Metal kernels (`xcrun -sdk macosx metal`) and C++ sources (`clang++ -std=c++20`).
- Architecture:
  - Header: `runtime/metal/kernels/common/moe_native_dequant.h` introduces `moe_gguf_segment_native`, `native_dequant32<F>`, and `NativeStagedColumn<F>`.
  - Formats: Native dequantization implemented for the 4 checkpoint formats: Down: `IQ4_NL` (type 20); Gate/Up: `IQ3_S` (type 21), `IQ3_XXS` (type 18), `IQ2_S` (type 22).
  - Fallback: Non-native formats (e.g. Q2_0 down or IQ4_XS gate/up) retain the legacy repack path on a per-layer basis.
  - Repack bypass: In `ExpertStore.cpp::stage()`, when `SPLASH_MOE_NATIVE=1`, native bytes are copied into the arena slot on the host CPU (~1 ms across 30 routed experts) and `threadgroups[0..2] = 0` is set on the indirect grid, eliminating `moe_expert_load` entirely (~490 ms GPU time saved).
  - Matmul dispatch: `ops/MoE.cpp` checks `SPLASH_MOE_NATIVE=1` and `routed.isNative`, dispatching `_native` variants (`moe_expert_gguf_m32l_a_native`, `moe_expert_gguf_m32l_gate_up_native`).
- Verification & Sabotage:
  - Test: `dev/tests/engine/moe_native_bitwise_test.mm` compares baseline repacked plane GEMM vs direct native dequant GEMM on real expert shapes at 603 and 2048 rows.
  - Sabotage switch: `SPLASH_MOE_NATIVE_SABOTAGE=1` flips output weights in `_native_sab` kernels. Test verifies mismatches are detected when sabotage is active, and verifies 0 mismatches when sabotage is off.

### T19 (agent), round 2: real tensors, pipelined matmul (engine f8d0291)
- REAL TENSORS (replaces the random-byte caveat for the bitwise claims): `dev/benchmarks/cpu_real_tensor_test.mm` reads the
  raw GGUF rows of the served model (`~/.kaplumba/models/splash-iq3`, Qwen3.8 IQ3_S, two shards), repacks them with the
  PRODUCTION `gguf_repack` kernel (parameters as model/GgufPreparation.cpp for a whole tensor), then compares the CPU
  dequant to the GPU dump (every element, bits, NaN included) and the CPU matmul to `gguf_prefill_<f>_r` (M=300, random bf16
  activations and residual). Result: 17/17 tensors ok, 0 mismatches, all six dense formats (q8_0 x3, q4_K x3, q5_K x3,
  q6_K x3, iq4_xs x3, bf16 x3 including hc_attn_down/hc_ffn_down (N320 K10240) and indexer.q_proj). Log: evidence/t19/agent/real_all2.log.
  The GGUF in this model has hc_attn_down/hc_ffn_down as BF16 (type 30), not q8_0 as assumed in the T19d hint.
- Run under gpujob (lock). Bug fixed on the way: GGUF reader null string deref in array skipping (exit 245 = SIGSEGV).
- PIPELINE (`runtime/ops/CpuMatmul.cpp`): fp32 activation block (rowBlock x K) converted once with NEON; column panels
  double-buffered: 8 dequant workers prepare panel p+1 while 2 sgemm workers (row split) run panel p; NEON bf16->fp32
  (vshll) and half->fp32 (vcvt); NEON bf16 store with RNE and scalar fallback for NaN lanes. FZ guard on every worker thread.
- Exactness of the pipeline: identical to the committed scalar version (4921e61) in 24 configs (blocks 512/256/300/64,
  panels 256/128/64/576, residual and not, partial last panel): 0 mismatches (`$TMPDIR/cpudq/cmp_old`, log cmp not kept).
- THROUGHPUT (sweep, `evidence/t19/agent/sweep_final.log`, incl. dequant, CPU only, no GPU):
  | shape | rowBlock | panel | ms | TFLOPS |
  |---|---|---|---|---|
  | M2048 N2560 K6144 | 512 | 256 | 41-42 | 1.5-1.6 |
  | M2048 N2560 K6144 | 1024 | 512 | 31-33 | 1.9-2.1 |
  | M2048 N2560 K6144 | 2048 | 512 | 27 | 2.38 |
  | M2048 N2560 K6144 | 2048 | 1024 | 27 | 2.40 (best) |
  | M2048 N320 K10240 (hc-down) | 2048 | 512 | 7.0 | 1.92 |
  | M2048 N320 K10240 (hc-down) | 2048 | 1024 | 6.8 | 1.97 |
  Sgemm alone at these shapes (2 workers): 3.1-3.4 TFLOPS aggregate (`sgemm_time.log`, bench_shapes). So the pipeline
  loses ~25% vs sgemm alone. GATE 2.8 NOT MET (best 2.40 at paste5k-like shape). Panel width does not matter once rowBlock is
  2048; the NEON store made no difference (store was not the limit).
- Scratch per the coordinator's rule (fp_peak, not 32 MB): rowBlock 2048 x K=6144 fp32 = 50 MB + 2 x 1024 x 6144 fp32 = 50 MB
  = ~100 MB at the best point; hc-down with 2048 x 10240 = 84 MB + 2 x 512 x 10240 = 42 MB = ~126 MB. Must come out of the
  lend and be released (not yet done; the test allocates with std::vector).
- Next (measure before building): remove the un-overlapped first panel per row block; check dequant/sgemm core contention
  (8 dequant workers + 2 sgemm on the P-cores: sample with `top -l 1 -stats pid,command,cpu` during the sweep); a 3-stage
  pipeline with sgemm split over 2 threads each on its own column half.
- T20d event API (engine commit 8dc0ff7, wt-58-conc, branch agent/prefill-58-conc). Header excerpt for T19d:
  `CommandGraph::gpuSignal(SharedEvent, uint64_t)` / `gpuWait(SharedEvent, uint64_t)` (CommandGraph.hpp):
  GPU-side encodeSignalEvent / encodeWaitForEvent inside the current command buffer; no split, 0 buffers counted,
  host-only exemption kept. CPU side unchanged: `SharedEvent::notify(value, cb)` (listener queue),
  `SharedEvent::signal(value)` (setSignaledValue). One event per prefill session, values increasing.
  Test `dev/benchmarks/gpu_cpu_event_test.mm` (kernels `gpu_cpu_event_ref.metal`; link libsplash.a; the test metallib needs
  residency.metal too): wait -> consumer read 42 = CPU value (PASS); sabotage-nowait -> read 0 (FAIL, detected);
  signal -> CPU listener read 7 (PASS); exempt (600 host steps + gpuWait) accepted and completed (PASS);
  exempt-wait (same with a real Wait) refused at 601 > 512 (control).
- Commit 8dc0ff7 also contains T20a (concurrent barrier-all encoding); split was not done, so T20a's speed gate is still open.
- Still open: T20a ABAB x5 (parity speed gate), T20a sabotage, T20b hazard levels, T20c gate.

### T19d feasibility (agent, after the event-API cherry-pick): NOT INTEGRATED; ceiling measured on paper, recommend stop
- Cherry-pick: engine `fb5cdf6` (= 8dc0ff7 T20d event API, applied cleanly onto f8d0291 in wt-58-cpu). NOTE: the
  coordinator said it carries T20a; it does (`Command::concurrent`, `Runtime.cpp prefillAsync` setConcurrent >= 512 rows).
- Where hc-down runs: `Qwen4ExpTarget::addPrefillMix` (Qwen4ExpTarget.cpp ~l.188): `linear.addPrefill(normalized, hyper.down,
  low, rows)` -> `addLow` -> `linear.addPrefill(low, hyper.up, gate)` -> `addMix`. 2 calls per layer x 48 layers.
- The BF16 hc tensors are NOT on the quantized tile: they are FLOAT segments (`isFloat`), run by `addGgufFloat`
  (kernels/shared/gguf_float.metal): fp32 operands, simdgroup 8x8 MMA (`sgmatrix::mma_acc`), fp32 output (FloatOutput).
  The CPU path so far produces bf16 (quantized-tile semantics). Bitwise equality to this kernel is UNVERIFIED (would need an
  fp32-output CPU variant and a compare against the float kernel; T17 says the 8x8x8 MMA is bitwise sequential fma, so
  likely, not proven).
- Work volume per prompt (paste5k, 4788 rows): hc-down = 2 x 4788 x 320 x 10240 x 2 flop = 31.4 GF per call, x 96 calls
  = 3.0 TF. GPU spends 408 ms on it (T0 table). CPU at 2.40 TFLOPS (incl. dequant; bf16 needs no dequant, so probably a
  bit more) would need ~1.25 s for ALL of it, i.e. 3x slower than the GPU.
- Best split (GPU share x, CPU 1-x, perfect overlap): T = max(0.408 x, 1.25 (1-x)) -> x = 0.75, T = 0.31 s, saving
  ~0.10 s = ~0.8% of a ~12.5 s TTFT, before the event/latency costs of 96 waits, the fp32-output proof, scratch and the
  model gate. Upper bound only; not worth the integration risk as the first target.
- Conclusion for the coordinator: the hc-down offload cannot pay. The GPU is already near its 7.7 TF exact floor on this
  work (2.1 ms per hc-down call vs 1.7 ms ideal). A CPU target has to take a large projection share (MoE or dense gate/up/down
  at ~30% of total matmul time) and do it off the critical path (look-ahead chunks), which the current dependency chain
  (layer L+1 needs layer L's output) makes hard inside one prompt.
- Not done: op-trace GPU idle at waits (no integration to trace); ABAB gate (no integration).

### Look-ahead on the last chunk (coordinator decision after T19d): analysis, NOT implemented
- Encoding order (QwenTarget.hpp addPrefillLayers, l.644-693): per layer, `addPrefillLayer(step, index)` for EVERY chunk
  (mixer incl. hyper mix and routing), then the layer's MoE subset loads (one for all chunks), then `addPrefillExperts` per
  chunk. So a layer's chunk 2 mixer comes after chunks 0 and 1's MIXERS and routing only (not their experts): the slack
  before chunk 2 needs its qkv/gate is the mixer+routing time of two chunks, not two full layers as the coordinator assumed.
- Chunk 2's mixer input is the output of addPrefillMix (hyper norm -> hc-down -> addLow -> hc-up -> addMix), so the CPU's
  input is ready only after that chain, which (per the dependency) lies inside layer L's chunk 2 part. Hoisting that chain
  to the end of layer L-1 for chunk 2 is a pure reordering: PrefillStep owns its scratch (Qwen4ExpTarget.hpp:72-76), and
  chunk 2's layer L-1 MoE is the last work it needs. So it is possible WITHOUT changing math, but needs: the hoist, a
  gpuSignal after the hoisted mix, a CPU listener starting the qkv/gate job of the last chunk, the GPU skipping those two
  dispatches for that chunk, a gpuWait before its first consumer, and the chunk's output rows written into the qkv/gate
  scratch the attention reads. Not written.
- Numbers: qkv + gate of 1460 rows = 2 x 1460 x (10240 + 6144) x 2560 = 122 GF = 51 ms per layer at 2.40 TFLOPS (CPU, incl.
  dequant). Chunk 0+1 mixer+routing time per layer is UNMEASURED (the coordinator's ~80 ms is a guess; the op trace would
  show it). Upper bound on the saving: qkv+gate share of dense time (~25% of the 4.83 s dense gguf_prefill) x chunk share
  (1460/4788 = 30%) ~ 0.36 s, not 0.6-0.75 s; the GPU idle at the wait is max(0, 51 ms - slack) per layer and the slack
  is about 70 ms GUESS, so near zero only if the CPU is not slowed by the SSD/PLE reader pool and MoE host threads.
- Unverified prerequisite: the qkv/gate prefill dispatch is gguf_prefill_<f>_a (EpNone, writes bfloat(v) with no +0 aux);
  the bitwise tests used the _r kernel with a zero aux. -0 vs +0 would differ on the _a path. Needs a check.
- Recommendation: do not start the integration on this estimate; first (1) op-trace the chunk-0/1 mixer+routing time per
  layer, (2) check the _a kernel's bitwise equality with cpuMatmulBf16 (+0 issue), (3) if slack >= 60 ms per layer, expect
  ~0.3 s at most.

### Look-ahead round: items 1 and 3 done, 2 and 4 NOT done (agent)
- (1) Ceiling recomputed: qkv+gate = 42% of dense MACs (coordinator), non-q80 dense trace 2.65 s, qkv+gate GPU time 1.11 s,
  last chunk 1460/4788 = 0.305 -> ceiling 0.34 s for qkv+gate, 0.21 s for qkv only (2.7% / 1.7% of ~12.5 s TTFT). The 0.6 s
  figure omitted the 42% share. Arithmetic in the agent's shell session; no trace yet.
- (3) `_a` kernel (gguf_prefill_<f>_a, bf16 out, no aux) bitwise vs cpuMatmulBf16 (no residual, which adds +0 like the GPU
  does for the zero aux): 8/8 real tensors, 0 mismatches incl. sign of zero (q8_0, q4_K x2, q5_K, q6_K, iq4_xs, bf16 x2),
  M=300. Log: evidence/t19/agent/real_a.log (`REAL_A=1 cpu_real_tensor_test`). Prerequisite (3) CLOSED.
- (2) Op-trace slack per layer: NOT measured (needs scratch build with bench/op_trace.diff and a model run under the lock).
- (4) Hoist + gpuSignal/gpuWait + CPU listener + gate: NOT built. Decision rule from the coordinator: build only if slack
  >= 60 ms per layer on most layers; slack is unmeasured, so the rule cannot be applied yet.

### CORRECTION to the look-ahead ceiling (coordinator, supersedes the 0.34 s figure above)
- The 2.65 s non-q80 trace time already is the non-q80 set only (qkv, gate, attn q/k/v, shexp gate/up). q80 (ssm_out,
  attn_output, hc, shexp down) is separate. Non-q80 MACs/token: GDN qkv+gate 41.9M x 36 = 1508M; attn q/k/v ~34.1M x 12 =
  409M; shexp gate/up 3.3M x 48 = 157M. qkv+gate = 1508/2074 = 73% of 2.65 s = 1.93 s.
- Ceiling: 1.93 s x 0.305 (last chunk) = 0.59 s for qkv+gate; qkv only 943M/2074 = 45% -> 1.21 s x 0.305 = 0.37 s.
  The 0.34 s / 0.21 s figures above are WRONG (42% factor was applied to the already-filtered 2.65 s).

### T19 (agent), round 3: op trace slack (step 2 DONE; step 3 gate MET; build NOT started)
- Scratch build: engine wt `~/.kaplumba/dev/wt-58-optrace` at fb5cdf6 + the op-trace diagnostic (saved as the worktree diff of MetalBackend.mm, not committed). Built via gpujob (build/splash, exit 0). `wt-58-cpu` restored to HEAD (MetalBackend.mm leftover removed; .orig matched HEAD).
- bench/op_trace.diff does NOT apply to fb5cdf6; the equivalent diff was regenerated against fb5cdf6.
- Trace needs BOTH `SPLASH_GPU_OP_TIMES=1` and `SPLASH_GPU_OP_TRACE=<file>` (plus `SPLASH_GPU_LABELS=1`). First run without OP_TIMES wrote an empty file.
- Run: paste5k, one rep, `evidence/t19/agent/optrace/job2.log` (RUN TRACE 1: TTFT 12.2 s, fp_peak 15.02 GB, idle 14.17 GB). Trace `evidence/t19/agent/optrace/trace.txt` (13003 lines). Prefill session = 7641 runs, busy 11.78 s.
- Layer/chunk identity: 144 `moe_route_select_f32_e512` = 48 layers x 3 chunks, in encoding order. Per layer: mixers of chunks 0,1,2 (each ends with routing), then subset loads, then experts per chunk (last op `moe_combine`).
- Slack per layer = end of layer L-1 chunk-2 `moe_combine` -> end of layer L chunk-1 routing (i.e. chunk 0+1 mixers). Script `evidence/t19/agent/optrace/slack.py`.
  Results (47 layers measured, layer 0 included in the first list): median 89.0 ms, range 86-104 ms (the one 125 ms outlier at layer 0). 47/47 layers >= 60 ms.
  Chunk-2 consumer (first y=160 or y=96 projection after chunk-1 routing) starts ~1.6 ms after that (the chunk-2 hc chain): median 90.6 ms.
- Chunk-2 projection GPU time (grid x=11 = last chunk; qkv y=160 + gate y=96): 391.6 + 149.4 = 541 ms per paste5k (x=13, the 2048-row chunks: 949 + 363 ms). Inferred from grid, not from labels; the ceiling is ~0.54-0.59 s.
- CPU need per GDN layer for chunk-2 qkv+gate (M=603, K=2560, N=16384): 2*603*2560*16384 = 50.6 GF, about 21 ms at 2.4 TFLOPS. Fits the 86-104 ms slack with margin.
- Gate (step 3 condition, slack >= 60 ms on most layers): MET.
- NOT done: the hoist of chunk-2 hc chain to layer L-1 end, the gpuSignal/gpuWait placement, the CPU listener, the scratch from the lend, and the gate. Integration needs edits in MetalBackend.* (owned by wt-58-conc) and in QwenTarget.hpp / Qwen4ExpTarget.cpp. Waiting for the coordinator to assign the MetalBackend part or clear the file ownership.

### T20 (agent) addendum (Haiku, 2026-11-17)
- T20b WIP built as `build-t20b` (engine wt-58-conc, uncommitted T20b diff on top of 8dc0ff7). Built via gpujob, exit 0.
- Identity x3 (default levels mode), `evidence/t20b/ident/r{1,2,3}.json`: short 6da90862..., chat4 c351f25a..., mid f9ffc9b4..., paste5k 47452f30... in all three runs = spec reference. PASS.
- T20a sabotage (barrier removed in the barrier-all path: `if (false && concurrentEncode && newLevel && !encoderFresh)`, scratch copy restored after the build, `build-sab-t20a`), run with `SPLASH_PREFILL_CONCURRENT=all`:
  `evidence/t20a/sab2/sab-barrierless/server.log` line 19: "maximum_prefill threw: target prefill row is not finite" and
  "runtime bootstrap failed [maximum_prefill]". Detected: the server fails at startup prefill, loud, with a diagnosable message. PASS (as detection).
  Note: an earlier attempt was killed by the runner's over-broad memory guard (not memory); the guard is fixed (commit a359b730 per coordinator).

### T19d integration (round 4, coordinator go): design facts found, build NOT yet started
Verified in wt-58-cpu (HEAD fb5cdf6), before any edit:
1. Event API exists and is sufficient: `CommandGraph::gpuSignal(SharedEvent,v)` / `gpuWait(SharedEvent,v)` (CommandGraph.hpp:69,72); CPU side `SharedEvent::notify(v, cb)` (MetalBackend.hpp:141) and `signal(v)` (:136). No MetalBackend/CommandGraph gap found so far.
2. HAZARD: `QwenTargetPrefillBuffers` (QwenTarget.hpp:273) is ONE object shared by all chunks of a layer; `normalized`, `gdnPacked`, `fullPacked` are used from row 0 by every step in turn (`step.buffers` is a const ref). Chunk 0 and 1 of layer L write them before chunk 2's mixer. So:
   - the hoisted chunk-2 hc chain (addPrefillMix -> b.normalized) must write a DEDICATED handoff buffer (rows2 x hidden, bf16, ~3 MB at 603 rows), not b.normalized;
   - the CPU output must go to a DEDICATED packed buffer (GDN ~603 x packedGdnWidth bf16, ~20 MB; attention fullPacked width), and the chunk-2 GDN/attention readers must read that buffer instead of b.gdnPacked/b.fullPacked. Writing into the shared buffer clobbers chunk 0/1.
3. MEMORY: those dedicated buffers add ~23 MB, which breaks "memory must not rise". They must come from an existing buffer that is dead while chunks 0/1 of layer L run. Not found yet. This needs a coordinator decision (accept +23 MB with a fp_peak gate, or find the aliasing slot).
4. STORAGE: CPU must read/write the handoff and packed buffers, so they must be BufferStorage::Shared (the prefill arenas are Private, RuntimeArenas.hpp:591-605). Weights: default allocation is Shared (MetalBackend.mm:327), but not yet confirmed for the prefill weight buffers used by the CPU matmul.
5. PLE layers (layer.ple, Qwen4Exp.cpp:125): addPleGather/ngram run on streams before the mixer hc, so the hoist must skip layers with ple. The trace shows ngram_embedding runs only for a few layers.
6. Consumers: GDN uses addPrefill(b.normalized -> b.gdnPacked) then GDN::addPrefill reading gdnPacked (QwenTarget.cpp:278-310); attention uses addPrefillProjection reading fullPacked (QwenTarget.cpp:312+) with windowed plans. The gpuWait must sit before those readers for chunk 2 only.
7. Sequencing: the hoist goes at the end of layer L-1's step 2 (after addPrefillExperts for step 2), signal after it, CPU listener runs cpuMatmulBf16 on the handoff rows (no residual, matches the `_a` kernel bitwise, real-tensor test), then signal. One SharedEvent per prefill session, value per layer.
Decision needed (memory): the dedicated buffers are ~23 MB. "Memory must not rise" forbids that unless an aliasing slot is found. Also decide whether the CPU is allowed to read the weights directly (needs Shared weight storage confirmed).

### T19d coordinator decision (round 5): lend + storage verified; build NOT started
(1) Memory via lend. Pattern from spec 52 build-x2 (wt-combo, uncommitted; read only):
    - `Runtime::sizePrefill` (wt-combo runtime/model/Runtime.cpp:652-690): `need` += `CpuPrefillSplit::kReserveBytes` (160 MB);
      `store->lendSlots(need - plannedPrefillBaseline + kLendMargin, ...)`; `cpu->arm(lent > 0)`.
    - `Runtime::restoreLentSlots` (Runtime.cpp:699): `cpu->release()` before `store->restoreLentSlots`.
    - `CpuPrefillSplit` (runtime/ops/CpuPrefillSplit.hpp:51-54) lives only in wt-combo. wt-58-cpu has `sizePrefill` (Runtime.cpp:652) with the same lend, but no CpuPrefillSplit.
    - For T19d: add the handoff bytes (last chunk rows x (hidden bf16 + packed bf16)) to `need` and arm/release the same way. NOT verified: how wt-58-cpu partitions prefill chunks. `sizePrefill` uses an even split (`prefillScratchRows(min(cap, ceil(rows/chunks)))`), but the trace used 2048,2048,603 (greedy). The last-chunk size must come from the real partition before the buffers are sized. Open.
(2) Storage, verified:
    - Weight images: `WeightImages.cpp:21` allocates with `BufferStorage::Shared` -> CPU can read planes via `contents()`.
    - `QuantizedSegment` (ops/Weights.hpp:59-84) has `plane0`, `plane1`, `meta` as MetalBuffers plus `formatId`, `outputSize`, `inputSize`, `columnOffset`.
    - A projection's segments tile its columns (Weights.hpp:94-110; `columnOffset` used at LinearGguf.cpp:506,596). CPU: one `cpuMatmulBf16` per segment into a temp [M][N_seg], then strided copy into the output at `columnOffset`.
    - Excluded from the CPU path: float segments (`isFloat()`) and projections with `rotated == true` (Linear.cpp:234 path). All other GGUF formats are covered by CpuDequant (44 format ids), including the q80/q6k/q5k/q4k/iq4xs/bf16 mix in the trace.
    - Fallback: any projection not on the CPU path runs on the GPU as before.
(3) NOT done: the hoist code, handoff/packed buffers, event wiring, CPU listener, feature flag, build, identity x3, sabotage, ABAB x5. Nothing was built in this round, and no GPU job ran.

### T19d build plan (round 6, coordinator "build now"): code facts verified, implementation NOT yet written
Verified (wt-58-cpu HEAD 38d36371 = fb5cdf6 code):
- Chunk partition is GREEDY: `Runtime::preparePrefill` (Runtime.cpp:2196-2225) fills chunks of `prefillArena->chunkRows()` in
  order. Last-chunk rows = rows - (chunks-1)*chunkRows, known at encode time from the chunks vector.
- All chunks of a command go into ONE graph (`prefillSteps(graph, ...)`, QwenTarget.hpp:620-630). So gpuSignal/gpuWait for the
  last chunk and its consumer sit in the same command buffer.
- Qwen4Steps tensor table (Qwen4Steps.cpp:95-135): `normalized`, `low`, `gate`, `branch`, `zeros` are NOT carried (shared by all
  chunks; `carried` = streams, weights, pleIndices). So the hoisted chunk-2 hc chain must not write them past the GPU read of the
  hoisted output. Use dedicated buffers for the handoff.
- The QSA indexer (Qwen4ExpTarget.cpp:294-304) reads `b.normalized` via addIndexerProjections. Under the look-ahead, the chunk-2
  attention indexer must read the handoff input instead (GPU-ordered, no CPU), or attention layers with an indexer stay on the GPU.
- GDN/attention mixer projection for chunk 2: `addPrefill(b.normalized -> b.gdnPacked | b.fullPacked)` (QwenTarget.cpp:278-340).
  The CPU output must go to a dedicated packed buffer; the chunk-2 GDN/attention readers switch to it after gpuWait.
- Prefill scratch is one arena (`prefill_`, Shared, Qwen4Steps.cpp:199-265). Dedicated handoff buffers belong in its layout
  (Qwen4Steps::layout / tensors), so `prefillScratchBytesFor` and the lend (Runtime.cpp:652-690) account them with no new path.
- Weights: Shared; segment planes via `QuantizedSegment::plane0/plane1Slot()/meta` (Weights.hpp:59-90), `contents()` on CPU.
  Projection segments tile output columns (`columnOffset`).

Planned change list (NOT done):
1. Qwen4Steps: `lookahead` section in layout (rows = chunk-2 rows max kPrefillRows=2048 when enabled; normalized bf16 hidden,
   packed bf16 max(packedGdnWidth, packedFullWidth)). Only when SPLASH_PREFILL_CPU != 0 and the command has >=2 chunks.
2. New runtime/model/PrefillLookahead.{hpp,cpp}: owns the SharedEvent (backend.newSharedEvent per command), the notify/signal
   schedule (value 2L+1 hoist done, 2L+2 CPU done), and the CPU job (cpuMatmulBf16 per non-float, non-rotated segment; strided
   copy into `packed` at columnOffset; sabotage variant shifts chunk-2 columns by one).
3. Qwen4ExpTarget::addPrefillLayers (QwenTarget.hpp ~644): at the end of layer L-1's step loop for the last step, encode the
   hoisted mixer input chain (addPrefillMix(mixerHyper, handoff.normalized)), gpuSignal(2L+1), register notify.
4. Qwen4ExpTarget::addPrefillLayer for the last step at layer L: skip addPrefillMix(mixer) and the projection; gpuWait(2L+2);
   readers use handoff.packed. Skip layers with PLE (layer.ple) and layers where any segment is float or rotated.
5. Gates: identity x3 (`bench/ident.py`), sabotage (CPU chunk-2 columns shifted by one, must change the output), ABAB x5
   (`bench/run.py`, arms `SPLASH_PREFILL_CPU=0` vs default), op trace (GPU idle at waits) via gpujob.
Status: plan verified against code; no code written this round; no GPU job run this round.
- T20a/T20b ABAB x5, `evidence/t20b/abab/` (run.py, arms REF = build-t20b SPLASH_PREFILL_CONCURRENT=0 serial, ALL = same binary barrier-all, LEV = same binary default levels), paired deltas vs REF:
  - ALL paste5k: +0.045 median (deltas +0.045, -0.011, +0.227, -0.047, +0.164), faster 2/5. paste8k: -0.003 median (+0.026, -0.003, +0.105, -0.065, -0.113), faster 3/5.
    Verdict: parity within spread on paste8k; paste5k median is +0.045 s with a wide spread, so "not slower" is NOT cleanly shown. Open.
  - LEV paste5k: +0.224 median (+0.224, +0.209, +0.283, +0.139, +0.352), faster 0/5. paste8k: +0.202 median, faster 0/5. LEV is SLOWER on every pair.
  - fp_peak GB medians: REF 15.377, ALL 15.341, LEV 15.309. No rise in any arm.
  - Identity of LEV was 3/3 above (same binary). Correct but slower: the gate (Amendment 5) fails for levels as built.
- Stale `build-t20a` removed (3 build-* dirs limit).
- T20b sabotage (drop the GDN state-chain hazard: accesses cleared for `prefill_gdn_scan` dispatches in hazardLevels; scratch
  patch, restored, `build-sab-t20b`, levels mode), `evidence/t20b/sab-gdn/sab-gdn.json`: short 6da90862 (= ref), chat4 c351f25a (= ref),
  mid a5534e98 (ref f9ffc9b4: DIFFERS), paste5k 22c5d35c (ref 47452f30: DIFFERS). Detected by the long prompts; the short
  prompts do not exercise the state chain. Detection PASS.

### T20c result (Haiku, 2026-11-17): GATE NOT MET for levels or window; barrier-all parity inside spread; default = serial
- Level structure (`evidence/t20b/levstats/`, SPLASH_PREFILL_LEVEL_STATS=1, paste5k, 28 segments): e.g. 3112 dispatches -> 2593 levels,
  widest level 3-4. ~1.3 dispatches per level, so levelization creates almost no real overlap; it adds barriers.
- Variant (a) window (`build-win`, original order, barrier only on a conflict since the last barrier, `windowBarriers`):
  identity 4/4 (`evidence/t20c/win/ident/ident.json`). ABAB (`evidence/t20c/win/abab`): 4 valid pairs (REF rep 4 failed with
  HTTP 503 from the server, `RUN FAILED`): paste5k deltas +0.087, +0.172, +0.264, -0.989 (median +0.13 s, 1/4 faster);
  paste8k +0.15, +0.19, +0.32, -0.61 (median +0.17 s, 1/4 faster). Slower. fp_peak medians REF 15.354, WIN 15.33 (not above).
  Verdict: NOT faster. Window has FEWER barriers than barrier-all yet is slower, so barrier count is not the cause.
- Variant (b) (same-weight adjacency): NOT attempted. Reason: window (in-order, no reordering at all) is already slower, so the
  reordering is not the root cause; the (b) rule would not remove the slowdown.
- Root cause status: NOT proven. Leading suspect: host-side hazard analysis cost at encode time (hazardLevels / windowBarriers run
  per dispatch on the CPU; hazardLevels scans all KV-family spans per dispatch, O(k^2) per segment). Not measured. Next step if
  revived: time the encode of one prefill on the CPU with the analysis off vs on (instrumented build), before any further variant.
- Default changed: unset SPLASH_PREFILL_CONCURRENT now = Serial (today's encoder). `all`, `levels`, `window` are opt-in only.
  Default identity check: `evidence/t20c/default/ident/ident.json` (run with no env var, build-win).
- Status: T20a barrier-all identity 3/3 + sabotage detected; ABAB paste5k median +0.045 (2/5 faster), paste8k -0.003 (3/5): parity
  within spread, not cleanly proven. Opt-in only. T20b identity 3/3, GDN sabotage detected (mid/paste5k md5 differ). Levels slower
  (+0.22 s paste5k, 0/5 faster): NOT adopted. T20c gate: NOT MET for any concurrent mode.

## T21a (agent) — R20a column-split feasibility, 2026-11-17: FAIL (R20 rejected per the gate)
Engine: wt-58-cpu, commit 8c24c10 (branch agent/prefill-58-cpu). Bench: `dev/benchmarks/cpu_gpu_split_test.mm` + `cpu_gpu_split_ref.metal`, `make cpu-split-bench`.
CPU change: `cpuMatmulBf16` gained `col0` and `ld` (defaults 0/0 = old whole-tensor call). Only `runtime/ops/CpuMatmul.*` and the Makefile touched; MetalBackend and CommandGraph untouched. The bench uses raw Metal and MTLSharedEvent (encodeSignalEvent / encodeWaitForEvent / notifyListener), not CommandGraph.
Deviation: the served model has NO q8_0 attn_qkv at N=16384. Real GDN attn_qkv is q6_K (type 14) N=10240 K=2560 (`blk.0.attn_qkv.weight`, splash-iq3 shards). q8_0 tensors are only N=2560 (ssm_out, attn_output, ffn_down_shexp). The bench uses the real q6_K tensor at N=10240. Both shapes asked (M=1664, M=1460) were run.
Splits: c = 7168 / 7680 / 8192 (70/75/80% of N, multiples of 64). 30 interleaved steps per point. Log: `evidence/t21a/run1.log` (gpujob t21, one run).

Results (median; GPU times from command-buffer GPUStartTime/GPUEndTime):
- BITWISE (both M, all c): combined vs GPU-only, 0 mismatches of 17,039,360 (M=1664) and 14,950,400 (M=1460). PASS.
- SABOTAGE (CPU output shifted one element): 2.99M-5.11M mismatches, all 6 cases detected. PASS. (The CPU output buffer has 64 bytes of padding so the shifted write stays in bounds.)
- CONTENTION: GPU [0,c) alone vs CPU running, ratio 0.997-1.001 (criterion 1.05). PASS.
- CPU rate: alone 1.27-1.35 TFLOPS on [c,N); while the GPU runs 1.03-1.12 TFLOPS.
- WAIT overhead (wake + release per step): c=7168 M=1664 0.515 ms (p90 0.637); c=7680 0.489 (p90 0.617); c=8192 0.488 (p90 0.560). M=1460: 0.509 / 0.493 / 0.511 ms. Median gate < 0.5 ms passes at 2 of 6 points, fails at 4 (borderline). Release (wait after CPU signal) median ~0.55-0.58 ms; wake term is ~-0.06 ms (timestamp granularity, clock check: GPU start minus host commit median 0.098 ms, n=192).
- SPEEDUP: combined is SLOWER than GPU-only at every c. M=1664: full N GPU-only 12.55 ms; combined 21.9 / 18.6 / 15.4 ms (c=70/75/80%), i.e. -43% / -33% / -19%. M=1460: 11.27 ms vs 19.3 / 16.2 / 13.9 ms (-42% / -30% / -19%). Gate >= +15%: FAIL everywhere.
- SHARED vs PRIVATE output (GPU-only full N): M=1664 12.588 ms shared vs 12.503 ms private (-0.7%); M=1460 11.286 vs 11.273 ms (-0.1%). No measurable cost of shared storage; the CPU needs it shared anyway.

Why it fails: the CPU is ~5x slower per column than the GPU at this shape (CPU 19.4 ms for 3072 cols => ~64 ms for all 10240; GPU 12.5 ms). A balanced split would need the GPU to take ~84% of columns, which predicts about 11 ms combined (about +13%), still short of +15% before any overhead. Sweep points below 70% CPU share never reach the balance point.

Not run: the old cpu_real_tensor_test regression after the CpuMatmul signature change (defaults keep the old call). Not run: an identity test on the model.
Gotchas: `gpujob` build of the Makefile target runs the engine's config stale checks at parse time; fine, but it's slow. zsh treats a `=====` line in a heredoc as a command, so use plain separators when printing sections.

## T21a follow-up (agent): CPU rate root cause, balance-point rerun, coordinator verdict rule
Engine: bench commit (see git log, branch agent/prefill-58-cpu). Log: `evidence/t21a/run2_balance.log` (gpujob t21, one run, rowBlock = whole M, c = 83.75 / 86.9 / 90.0 %).
(1) ROOT CAUSE of the CPU rate (1.27-1.35 TFLOPS in run1 vs 2.40 in T19c):
- Config, not the kernel. `cpuMatmulBf16` default rowBlock = 512, so each call re-dequantizes every panel once per 512 rows: 4 dequant passes at M=1664, 3 at M=1460. T19c's 2.40 was rowBlock 2048 (`sweep_final.log`).
- Dequant itself is cheap: one pass over [c,N) = 0.26-0.41 ms. Passes x 0.41 ms is 1.6 ms of the 15.6 ms call at rowBlock 512, so most of the gap is smaller sgemm blocks, not dequant.
- Thread config unchanged from T19c: 8 dequant workers and 2 sgemm workers on the user-interactive global queue, Accelerate default threads. Not sampled with top, so the SME thread count is not verified.
- Remaining gap to 2.40: different shape (K=2560, CPU columns 1024-1664 only). Rate with rowBlock = M, CPU alone: c=83.75% 1.39 TF, 86.9% 1.75 TF, 90% 1.82 TF; while the GPU runs 1.31-1.44 TF.
- Config fix in the bench: `rowBlock` arg, default whole M. Product implication: rowBlock = M means fp32 A of M x K (17 MB at M=1664, 84 MB at M=2048 K=10240). That memory question must be decided before any product version.
(2) BALANCE POINTS (rowBlock = M), median per step, GPU-only full N = 12.47 ms (M=1664), 11.26 ms (M=1460):
- M=1664 c=83.75%: combined 10.80 ms, +15.4%; wait median 0.252 ms (p90 1.71); bitwise 0 mismatches; sabotage detected.
- M=1664 c=86.9%: combined 10.92 ms, +14.1%; wait median 2.23 ms.
- M=1664 c=90%: combined 11.28 ms, +10.7%; wait median 4.02 ms.
- M=1460 c=83.75%: combined 9.56 ms, +17.8%; wait median 1.23 ms (p90 2.37).
- M=1460 c=86.9%: combined 9.82 ms, +14.8%; wait median 2.46 ms.
- M=1460 c=90%: combined 10.16 ms, +10.8%; wait median 4.15 ms.
- Bitwise: 0 mismatches at all six points; sabotage detected at all six. Contention ratio 0.999-1.005.
CAVEAT on the wait metric: release = consumer end minus CPU signal. The consumer is a separate command buffer behind the dense command buffer on the same queue, so when the CPU finishes first the "release" includes GPU work still in flight. The wait figures are therefore upper bounds on the handshake cost, and the c-dependence (0.25 to 4 ms) is largely this queue effect. A clean measurement needs the wait encoded in the same command buffer as the dense work.
VERDICT (coordinator rule: PASS if best c >= 8% faster with median wait < 0.6 ms):
- M=1664: PASS (best c 83.75%: +15.4%, wait 0.252 ms, subject to the caveat above).
- M=1460: FAIL on the wait (best c 83.75%: +17.8% but wait 1.23 ms; the next c fails both at 14.8% / 2.46 ms).
- Overall, requiring both M values as R20a asks: FAIL.

## T21b (agent) — R20b GDN attn_qkv CPU+GPU column split, 2026-11-17: correct and not-higher memory, speed gate NOT met (paste5k 3/5 pairs)
Engine: wt-58-cpu, branch agent/prefill-58-cpu, commit 8619e52 (on top of 089295b). Binary: `build-t21b/splash` (BUILD=build-t21b). Evidence: `evidence/t21b/` (ident/{r1,r2,r3,sab}, abab/, abab.log, summary.txt).
Flag: `SPLASH_PREFILL_CPU_SPLIT=1` (default off). Knobs: `_GPU_PCT` (83.75), `_MIN_ROWS` (512), `_LOG`, `_SABOTAGE`.

Design (as built):
- `ops/CpuColumnSplit.{hpp,cpp}`: one MTLSharedEvent per process, values allocated 2 per use at graph-build time (v, v+1). `begin()`: `graph.gpuSignal(event, v)` (encoded after every earlier dispatch of the command) + `event.notify(v, job)`; job = `cpuMatmulBf16(col0 = c, ld = 12544, out = gdnPacked)`, then `event.signal(v+1)`. `end()`: `graph.gpuWait(event, v+1)` right after the GPU's qkv/gate/alpha-beta dispatches, before `GDN::addPrefill` (the first consumer). Hook: `QwenTarget::addPrefillMixer(GDN)` only; no other projection, nothing across layers or chunks.
- GPU side: `LinearBuffers::firstSegmentColumns` / `Linear::addPrefill(..., firstSegmentColumns)`: in `addGgufPrefill`'s segmented dispatch only `cols[0]` of the projection's first segment is reduced to c (a multiple of 64; c = 8576 = 83.75% of 10240). Other tiles/offsets unchanged. Any other tile or the epilogue/leading-input path throws instead of silently ignoring it.
- CPU side: `cpuMatmulBf16` got a `CpuMatmulScratch*` (5 kernel-mapped regions via mmap, unmapped by release()), rowBlock = whole M (one dequant pass). Sizes: A = M*K*4 (M=1664,K=2560: 17 MB), 2 panels 5.2 MB, C = M*256*4. Measured scratch 24-28 MB, reserve 96 MB.
- Memory: `Runtime::sizePrefill` adds `CpuColumnSplit::kReserveBytes` to the scratch need, and arms the split only when the lend of expert slots happened (`lent > 0`); `restoreLentSlots()` calls `release()` before the slots come back. Short commands (< 512 rows, or no lend) run unsplit: follow-ups are untouched by construction.
- Makefile: CpuColumnSplit/CpuDequant/CpuMatmul added to ENGINE_CPP_SOURCES, `-framework Accelerate` to ENGINE_LINKFLAGS, and `-Iruntime/cpu/shim -ffp-contract=off` for the two host-dequant objects only.
- The CPU job aborts the process if `cpuMatmulBf16` returns false (a silent half-written output is worse). Only the 8 formats T19c proved (q4_K, iq4_xs, q5_K, q6_K, q8_0, q4_0, bf16, af8g32) split.
- Invariant to keep: event values are allocated at graph-build time, so commands must be submitted in build order (one graph per command, prefillAsync does). Out-of-order submission would let a later value satisfy an earlier wait before its CPU job ran.
- Sign-of-zero: the CPU adds +0 (the `_r` kernel's zero aux) while production uses the `_a` kernel (bfloat(acc), no add). They differ only for an exact -0 sum, which the accumulation from +0 cannot produce; the identity md5s confirm.

Results (`evidence/t21b`):
- Identity x3, flag ON, GPU lend active ("[lend] scratch ... lent", "[cpu-col-split] jobs N"): short 6da90862..., chat4 c351f25a..., mid f9ffc9b4..., paste5k 47452f30... in r1, r2, r3 = the reference md5s, stable.
- Sabotage (CPU columns written one element late, `_SABOTAGE=1`): mid 0f544f09... and paste5k 9aab106c... (reference f9ffc9b4..., 47452f30...): the output changes, as it must. Failure mode: a one-element shift leaves column c stale and overwrites column 10240 (a gate column) with CPU data.
- ABAB x5 (same binary, flag 0 vs 1; TTFT s, median of 5; pairs where ON is faster):
  paste5k OFF 12.31 / ON 12.01, delta -0.20 s (-1.6%), faster in 3/5 (deltas -0.37 -0.20 +0.01 -0.26 +0.07).
  paste8k OFF 18.98 / ON 18.61, delta -0.29 s (-1.5%), faster in 5/5.
  followup turn1/2/3: +0.02 / +0.04 / +0.03 s, within noise (these commands are < 512 rows or unlent, so the split is off; 2/5 faster each).
  fp_peak GB: OFF 14.96 15.00 14.93 15.03 15.00 (median 15.00); ON 14.91 14.88 14.94 14.90 14.95 (median 14.91). Not higher in any pair.
- GATE: identity PASS, sabotage PASS, fp_peak PASS, paste8k PASS, followup PASS (no change). **paste5k: faster in 3/5 pairs, gate needs 4/5: FAIL by one pair.**
- Why the effect is this small: the T21a saving is ~1.7 ms per qkv call (10.8 vs 12.5 ms at M=1664) x ~30 GDN layers x 3 chunks ~ 0.15 s on a 12 s prefill (1.3%), measured 0.20 s. The run-to-run TTFT noise of this prompt is +-0.3 s, so a 4/5 pair gate cannot be reliably met by this projection alone. CPU job in the model: ~10.7 ms per call (jobs 36, 385 ms in the first prompt), i.e. balanced with the GPU part.
- Not done: no tuning of `_GPU_PCT` (one variant would not clear the noise either); other projections (the larger saving) are T21c-and-later scope.
Cleanup: `build-t21b` kept in wt-58-cpu (no worktree removed, no harness files added).
