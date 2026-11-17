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

## Amendment 8 plan (R18 CPU co-compute)
- Worktree `~/.kaplumba/dev/wt-58-cpu`, branch `agent/prefill-58-cpu` from agent/prefill-58 HEAD (5b98b36: T2, T4a, T16);
  own `build*/` dirs. New files owned by the R18 agent: `runtime/ops/CpuDequant.{hpp,cpp}`, `runtime/ops/CpuMatmul.{hpp,cpp}`,
  a dequant-dump kernel `runtime/metal/kernels/shared/cpu_dequant_ref.metal` (test-only entry), tests under `dev/benchmarks/`
  or `engine-tests/`. Integration touches `runtime/ops/LinearGguf.cpp` (dense prefill dispatch) and the prefill step encoding
  (QwenTarget.hpp addPrefillLayers / Qwen4ExpTarget.cpp) — no other agent edits these now (MoE agent: moe_gguf.metal, MoE.*;
  attention agent: sparse_attention, hyper_connection, gdn). R18d touches MoE.* → only after the MoE agent is done.
- Reference prototype to mine (do not merge as is): spec 51 `wt-prefill` commit 82d2daa (CpuPrefillSplit: Accelerate
  sgemm, bf16 conversion, mmap scratch, hostDeferred/resume — the resume() host step is what idled the GPU 1.13 s; replace it
  with MTLSharedEvent signal/wait) and spec 51/52 notes (memory: Malloc Large not returned → mmap).
- Order: T19b (dequant, bitwise) → T19c (matmul worker, bitwise + throughput) → T19d (dense integration, column split; then
  look-ahead) → T19e (MoE, later). Measure after T19d: GPU idle time before CPU-fed consumers must be ≈ 0 (op trace).
- Risks: CPU threads compete with the PLE reader pool / SSD readers (measure SSD read rate during prefill); event-wait
  granularity (each wait splits a command buffer — batch per layer); E-cores unsuitable for SME (cpumix2 pending).
- R18 → T19a-e.

## Amendment 9 plan (R19 GPU overlap)
- Worktree `~/.kaplumba/dev/wt-58-conc`, branch `agent/prefill-58-conc` from 5b98b36. Owner of
  `runtime/metal/MetalBackend.{hpp,mm}` and the command-graph files (`runtime/metal/CommandGraph*`); the R18 agent must not
  edit these (it requests any event/signal API it needs through the coordinator, who serializes the two agents on them).
- Steps: T20a concurrent encoder + barrier after every dispatch (parity), T20b hazard DAG + levels (read-only registration
  for weight allocations: find where model weights are allocated — runtime/model/*Weights*, ExpertStore), T20c gate.
- Risk: a hidden hazard (data reached through gpuAddress / page tables / indirect args not bound as a buffer). Mitigation:
  audit every kernel that dereferences device pointers it did not get as a bound buffer (grep `device` pointer casts from
  ulong / `as_type<device`), and treat their bound tables as written.
- R19 → T20a-c.

## Amendment 10 plan (2026-11-17 09:30, coordinator; user: "a Sonnet manages all agy instances, they report to it")
- One Sonnet "agy manager" agent owns every agy (Gemini CLI) job for spec 58: launches them (max 2 at once, retry on 503),
  reads their output, verifies claims against the code (file:line), sends follow-ups until the deliverable is correct,
  checks patches with `git apply --check` in a scratch worktree and compiles them ONLY via bench_common/gpujob.py
  (never loads the model, never runs a GPU job except a build through the runner). It reports verified deliverables
  to the coordinator; implementers (Haiku) then gate them.
- Jobs: (h) T19d CPU look-ahead patch (prompt ~/.kaplumba/scratch/research/agy/r48/h.prompt), (g) T18 native-layout
  expert kernels (g.prompt), (f) pre-GPU host-time fix (f.prompt), (i) T10b cross-chunk merged expert tiling design + patch.
- Manager writes its log to `agy_manager.md` in this folder; it does not edit tasks.md.

## Amendment 11 plan (2026-11-17 09:50, user: "hand over the rest to agy")
- agy now also implements and gates (replaces Haiku implementers for the remaining spec 58 work). The Sonnet agy manager
  (Amendment 10) assigns ONE narrow job per agy run: apply a verified patch in its own scratch worktree, build, then
  identity x3, sabotage, ABAB x5 (Amendment 5 gate) — every build/model/GPU command submitted ONLY via
  bench_common/gpujob.py. The manager checks the evidence files itself before reporting a task accepted/rejected.
- Order: T19d (h patch, verified + compiles) -> T18 (g) -> T10b (i) -> pre-GPU (f) -> T6 integration of all accepted
  commits + final ABAB x3 vs build-ref.

## Amendment 12 plan (R20)
- **Worktree:** wt-58-cpu (agent/prefill-58-cpu, fb5cdf6), which has CpuDequant/CpuMatmul and the event API.
- **T21a** is a new standalone bench, dev/benchmarks/cpu_gpu_split_test.mm, plus its Makefile entry.
  - It loads real tensors the way cpu_real_tensor_test.mm does.
  - It runs the production GPU dense kernel on a column sub-range (as a narrowed N, or with an offset on the output
    pointer), and runs the CPU worker on the remaining columns.
  - Synchronisation uses gpuSignal/gpuWait and SharedEvent::notify/signal, as in gpu_cpu_event_test.mm.
  - It sweeps c over {N·0.70, 0.75, 0.80}.
  - It is run only via gpujob.
- **One agent (Haiku), narrow scope:** T21a only. It reports the three numbers and a pass/fail, then stops.
