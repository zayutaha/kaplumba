# Plan — spec/ideas-25tps/58

## Time budget (spec 52 T6n profile, TTFT 13.08 s; refresh in T0)

```text
pre-GPU host (lend copy 0.49 + setup)      ~1.3 s   -> R2
dense gguf_prefill (all formats)           4.83 s   (90-94% of peak; only hc-down is off: R1)
MoE gate_up + down                         4.34 s   (floor 2.9 s; M64/KS64 dead)
moe_gather_rows_list                       0.47 s   -> R3
moe_expert_load                            0.47 s
attention 0.56, gdn 0.42, indexer 0.36     1.34 s   -> R4 (indexer)
hyper_connection 0.36, router 0.17, misc   ~0.6 s   -> R4 (router)
GPU idle                                   0.35 s
```

## Worktree, build, harness
- Engine repo worktree: `git -C ~/.kaplumba/dev/wt-gpufloor worktree add ~/.kaplumba/dev/wt-58 -b agent/prefill-58 e67ec88`.
  Build: `make -j8 build/splash build/splash.metallib` in wt-58 (own `build/`). Freeze each accepted build as
  `build-<task>/` (copy `splash`, `splash.metallib`, `host-step.metallib`). `build-ref/` = e67ec88.
- Harness: `spec/ideas-25tps/58-prefill-800-exact/bench/` = spec 52's run.py/ident.py (PORT 19058, WT wt-58,
  BASEBIN build-ref). Engine defaults since spec 55/57 need no env flags.
  - identity: `python3 -u bench/ident.py <evidence-dir> <label> --bin <build>/splash`
  - ABAB: `for r in 1 2 3; do python3 -u bench/run.py <ev>/r$r 1 --scen followup,paste5k,paste8k "REF:BIN=<a>/splash" "NEW:BIN=<b>/splash"; done`
  - profile: apply `bench/op_trace.diff` in a scratch build `build-prof/` (never commit it), run with
    `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_OP_TRACE=<file>`, aggregate with `bench/trace_agg.py`.
- Run long chains with `caffeinate -ims` and `run_in_background`; never two model processes.

## Touchpoints
- R1: `runtime/metal/kernels/**/gguf_prefill*` (dense prefill kernel) + its dispatch in `runtime/ops/` (find the
  hc-down call site: q80 N=320 K=10240). Split-K into a fixed number of K slices writing fp32 partials to an
  explicitly owned fixed-size scratch, then a deterministic reduce (fixed order). Scratch must come out of
  existing prefill scratch / lent slots: fp_peak may not rise.
- R2: `Runtime.cpp` (`sizePrefill`, `lendSlots`, `restoreLentSlots`), `ExpertStore.cpp` (`resizePools`, GPU copy
  since spec 54). Order: measure the pre-GPU span with timestamps first; then overlap the lend copy with the
  first layers that do not need lent memory, or lend lazily per layer.
- R3: `runtime/metal/kernels/shared/moe_gguf.metal` (`moe_expert_gguf_m32l_gate_up`, `moe_pair_steps`),
  `runtime/ops/MoE.*` (gather dispatch). Load activation rows through the subset row list instead of a gathered
  buffer; keep the accumulation order identical so outputs stay bitwise.
- R4: indexer score kernel and router float matmul (find by op name in trace).
- R5: standalone microbenchmark outside the engine (`scratch/` or `dev/benchmarks/`, not shipped): Core ML
  MLProgram matmul at shapes 2560x6144, 6144x2560, 320x10240 (+ the q6k/q5k shapes in the profile) with
  rows 1664/2048, compute units = CPU+NE, timed alone and while a GPU q80 loop runs (spec 50 `sg-peak-benchmark`
  style). Exactness: compare ANE output vs GPU kernel output (max ulp diff), then decide whether a
  token-identity experiment is warranted. Weight format: can q8_0 / q4_k / q5_k / q6_k be expressed exactly in a
  Core ML blockwise-quantized constant that ANE executes without expanding to fp16 in memory?

## Sequencing
T0 → T1 → T2 → T3 → T4 (product tasks, one Haiku agent, serial: shared model + shared files).
T5 (R5 research) may run in parallel by a second Haiku agent: it never loads the model; its GPU loop competes for
the GPU, so it must not run during the T-agent's ABAB windows (check `pgrep -f '[s]plash serve-native'`).

## Risks / fallbacks
- Bitwise drift from changed reduction order (R1, R3): identity gate catches it; fall back to fixed-order variant.
- Memory: any new scratch must be lent/reused; measure fp_peak in the same ABAB.
- Noise: spec 52 saw 13.0-15.4 s for one binary; require ABAB ×3 and median beyond spread; thermal drift r1→r3
  means always interleave.

## Requirement → task
R0→T0, R1→T1, R2→T2, R3→T3, R4→T4, R5→T5, acceptance 2→T6.

## Amendment 1
- Order after T1-T4: T9 (R7, largest) → T7 (R6) → T8 (R8). Same gate as T1-T4. R7 starts as research: a standalone
  microbenchmark of the m32 expert kernel at paste5k's real per-expert row counts (dump them from a T0-style trace),
  varying one factor at a time; record negative results.
- R6 touchpoints: Qwen4ExpTarget.cpp (`addPrefillLayer` mixer/combine/ffnHyper for the last layer, `addPrefillEnd`),
  attention/indexer ops that take a query row range. K/V/indexer-key stores keep all rows.
