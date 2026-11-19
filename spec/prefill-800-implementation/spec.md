# Exact cold prefill toward 800 tok/s

## Goal

Prepare an implementation path for the confirmed fresh 4,788-token Splash paste to reach 800 tok/s (time budget = observed input tokens / 800 s; about 5.985 s at 4,788 tokens), while preserving token-identical answers, current follow-up behavior, and no increase in peak physical footprint on the same M4 Pro. The current evidence does not establish that 800 tok/s is feasible. Work starts by establishing a reliable ledger and safe direct-run protection, then tests accepted CPU co-compute and cross-chunk expert tiling against measured value.

## Confirmed scope

User authorization, 2026-11-17: implement the reviewed `spec/prefill-800-review/PLAN.md`; same M4 Pro only; no new or external hardware; identical answers; no increased peak footprint; follow-ups unchanged. The target is the Splash Qwen/MoE runtime referenced by spec 58; use the exact frozen prompt and model, and record the observed token count (4,788 is the current approximate count). Compute the target time as observed input tokens / 800. Do not silently substitute the separate Rust/Gemma model.

## Non-goals / restrictions

- No approximation, answer-quality loss, KV or weight quantization change, expert skipping, layer skipping, model substitution, prefix caching, prompt changes, or cross-layer look-ahead.
- Preserve current prefill chunk boundaries and per-chunk GDN/KV/cache semantics. T10 one-chunk-per-command failed identity.
- No additional hardware or offload. No full unquantized weight copy, context-sized scratch, or net peak-memory increase.
- Never disable the live 18 GiB process guard. Do not use `gpuq`, `gpujob.py`, a FIFO queue, or an external lock to serialize model runs. A model run must start directly; Splash itself must own a nonblocking kernel lock on the Rust engine’s canonical path (including `KAPLUMBA_HOME`/`HOME` fallback semantics) and return exit 75 when busy. Never launch the unprotected frozen 681fb7b binary: the runnable control is 681fb7b plus only the reviewed lock safety patch. If another process is busy, do useful non-GPU work and retry later.
- Use `SPLASH_FORCE_LOAD=1` for the Splash load-admission path where applicable; it must not disable the guard. Existing Splash `ProcessFootprintGuard` uses versioned `proc_pid_rusage(RUSAGE_INFO_V4)`; preserve it. Do not hand-roll unstable `task_info` offsets.
- No deployment, launcher replacement, or user-facing serving changes.

## Requirements

1. **Safe model process (T0):** inspect Splash `runtime/main.mm` and confirm the existing 18 GiB `ProcessFootprintGuard` starts before model loading. Add a process-lifetime engine-owned nonblocking `flock` on the canonical `~/.kaplumba/gpu.lock` used by the Rust engine, acquired before checkpoint inspection/model allocation; busy returns `EX_TEMPFAIL`/75 immediately. Verify release on normal return and process termination. No external process may hold the engine lock on behalf of Splash.
2. **Execution rule (T0):** run all Splash model processes directly from their per-agent worktree binary. Benchmark/identity drivers must not enqueue, wait for a model slot, or mask a busy exit. A direct process returns 75 for retry. Keep the guard active. Record the exact direct invocation and prompt transport after inspecting the existing server protocol.
3. **P0 ledger:** freeze the accepted `681fb7b` source/reference evidence and collect a repeatable, non-overlapping TTFT/work/host-time/footprint ledger for the exact scenario. Record chunk lengths, actual route counts, live vs padded work, CPU participation, inclusive waits vs GPU idle, follow-ups and OS `phys_footprint`. Resolve known identity/sabotage proof gaps before optimization claims. Budget independently recomputes the 800 tok/s gap before any P1/P2 product work.
4. **P1 CPU:** re-gate accepted T21b commit `8619e52` against `681fb7b`; do not use the 3/5 original gate as a failure because T21b was accepted under Amendment 5. Keep T21b2 stash out. Test one actual projection only: GDN `attn_qkv`, first proving the unknown 1024-column CPU panel’s exactness/sabotage behavior and page-rounded scratch within the existing 96 MiB reserve; then measure same-step timing. Keep the split ratio fixed initially, and vary it only if the panel experiment is exact and faster. Defer row splitting and any additional projection pending a separate spec. Preserve per-row K accumulation order, output rounding, nonlinear epilogues, supported-format fallback and same-step event ordering.
5. **P2 MoE:** prototype R9b cross-chunk expert tiling while keeping prompt chunks intact. Use captured actual routes and the existing T10b per-route probe. Recalculate the historical −0.47 s R9b simulation estimate after accepted tail optimization; do not claim it as a measured gain or add tail savings twice. Precompile pipelines before the probe; a compiler timeout is unresolved, not a negative bitwise result.
6. **Exactness and test proof:** for every changed path, compare real-shape intermediate outputs bitwise, sabotage the exercised path and observe a diagnostic failure, then repeat identity on short/chat4/mid/paste5k (≥3 each), paste8k and multi-turn scenarios. Do not state test coverage without observed sabotage failure.
7. **Performance and memory gates:** interleaved ABAB with ≥5 pairs against the immediately accepted build. Apply Amendment 5 for changes proven bitwise: microbench ≥3% and faster in ≥4/5, then model median paired difference ≤0 for paste5k and paste8k; for paths without that proof, require the full stricter speed gate from the coordinator plan. `fp_peak` must not increase at finer granularity than rounded GB; paste8k and follow-up must not regress. Final integrated end-to-end comparison is required.
8. **Isolation:** separate worktree and build directory per owner; no concurrent edits to same files. Only one model/GPU run active across all agents. Builds and non-GPU tests may be parallel. Root coordinates the single GPU run owner and stops any agent from waiting on a GPU queue.
9. **Reassess target:** after accepted changes, recalculate W/G/C/H/N and the feasible schedule. Claim 800 only with repeatable end-to-end ≤5.985 s and all identity, memory and follow-up gates met. If the evidence cannot support it, report measured status and remaining gap.

## Acceptance criteria

- Direct Splash execution cannot create a second concurrent model process; busy is immediate exit 75. The 18 GiB live guard remains armed and has sabotage/unit evidence.
- P0 provides a reconciled, non-overlapping time/work ledger with source data, identity evidence and exact commands.
- P1 and P2 each have independent exactness, sabotage, paired speed and footprint evidence; rejected ideas and negative results are retained.
- The coordinator plan names accepted commits and recomputes target feasibility without double counting.
- The 800 claim is either demonstrated end-to-end under the full gates or explicitly remains unachieved.

## Open questions

- None about user intent. P0 must resolve the existing source-control/evidence facts (including exact prompt delivery and direct server protocol) before any model run; uncertainty is not permission to use the historical queue wrapper.

## Amendment 1 (user, 2026-11-17): model runs go through the single GPU runner

Overrides the "do not use gpujob.py" and "start directly" text in the restrictions, R1, R2 and T0.3.
- Every build, test binary that touches the GPU, and model/server run goes through
  `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py <who> --timeout <s> -- <cmd>`.
  Spec 59 (freebuff) uses the same runner at the same time; the runner serializes them. Never start `splash` /
  `serve-native` outside it.
- T0's in-process nonblocking lock is still implemented as extra safety (busy = exit 75). It must not deadlock with the
  runner: the runner holds `~/.kaplumba/model-run.lock` in its own process; Splash takes the separate canonical
  `gpu.lock` in its own process. Verify a job launched through gpujob acquires it and releases it at exit.
- The runner's memory-pressure kill stays on. The 18 GiB in-process guard stays on.

## Amendment 2 (user, 2026-11-17): memory budget +500 MB

The user allows peak memory (OS phys_footprint) to rise by up to **500 MB** over the 681fb7b control for this spec
("it's allowed 24mb you can add up to extra 500mb if you need"). This replaces "no increase in peak physical footprint"
/ "fp_peak must not increase" in the goal, restrictions and R7. Every change still reports its footprint delta, and the
sum over all accepted changes must stay ≤ +500 MB. Consequence: P2.2 candidate C1 (merge all chunks, +24.9 MB reserve,
~-0.43 s DERIVED) is now admissible and preferred over C3 (~-0.21 s). The 18 GiB process guard is unchanged.

## November 19 decision on the 4,788-token paste

Use the measured workload and admission gates in [the feasibility specification](feasibility-4788.md) for P0.2, P1, P2 and C2. The primary acceptance limit remains 5.985 seconds from request submission to first visible token. Accept only the integrated result under the existing identity, follow-up and physical-footprint gates. The feasibility specification records which approaches the evidence rules out and what a replacement design must demonstrate.
