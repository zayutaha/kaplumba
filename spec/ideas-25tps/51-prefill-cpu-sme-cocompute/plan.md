# plan — spec/ideas-25tps/51

## Ownership / sequencing

- Phase A (T0–T2, this spec's implementer): new files only — `runtime/ops/CpuLinear.{hpp,cpp}` (+ NEON
  dequant `runtime/ops/CpuDequant.{hpp,cpp}`), a standalone test `dev/tests/engine/cpu_linear_test.mm` and
  benchmark `dev/benchmarks/cpu_linear_benchmark.mm`, Makefile/native.mk entries for them. Worktree
  `~/.kaplumba/dev/wt-prefill-gpu` (branch agent/prefill-gpu) — continue there.
- Phase B (T3–T4, integration): touches spec 49's files (model/QwenTarget.cpp, Qwen4ExpTarget.cpp, ops/
  LinearGguf.cpp column ranges, Runtime.cpp). Done after spec 49's T3/T5 land, by whichever agent the
  coordinator assigns, on top of agent/prefill.

## Design

```text
GPU: norm(layer l) ──signal E=v──► GPU columns [0, Ng) of proj ───────────────► wait E2=v ─► consumer
CPU worker:        wait E=v ─► convert input rows bf16→fp32 (once per layer input)
                               dequant W[Ng:N) slice → fp32 (prefetched one projection ahead)
                               cblas_sgemm(rows × (N−Ng) × K) → epilogue → bf16 into output[:, Ng:N)
                               signal E2=v
```
- Weights: the GGUF planes in the shared Metal buffers (unified memory) — read directly by the CPU.
- fp32 dequant of a slice: transient scratch, double-buffered (two slices); size bound by the largest slice
  (e.g. 0.35 × 10240 × 2560 × 4 B ≈ 37 MB) — budget comes from memory already freed for prefill (spec 49
  T5 arena borrowing); T0 measures exact bytes.
- Activations: input rows (rows × K bf16) → fp32 scratch (2048 × 6144 × 4 B = 50 MB max) — same budget.
  Chunk the rows (e.g. 512-row blocks) to bound scratch if needed.
- Threads: Accelerate uses the P-cores' SME; dequant/convert on E-cores; SSD readers and host code keep
  their threads (measure interference with SSD read rate).
- Epilogues: match GPU semantics exactly in structure (plain store, residual add, up×silu(gate)) in fp32
  then round to bf16 like the GPU path.
- Split ratio per projection from T0 throughput: Ng/N = GPU_rate / (GPU_rate + CPU_rate_eff).

## Risks

- Power/thermal limit under sustained combined load (T0 sustained test).
- CPU contention with SSD reader threads and host scheduling (measure SSD GB/s with CPU busy).
- Sync latency per projection (~100–200 sync points per paste) — measure; batch several projections per
  CPU job if needed.
- Memory: scratch must come out of existing budget.

## Requirement → task

R1→T0; R2→T1,T2; R3→T3; R4→T4.
