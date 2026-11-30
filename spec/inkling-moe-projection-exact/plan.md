# Technical plan

## Architecture and data flow

Studio gateway `18821` forwards to the source-matched Splash native service `9321`. The same source checkout contains a direct Metal attribution harness. Profile evidence shows the existing MoE projection path dominates both requested metrics. Source changes are made in a separate worktree; only after unit/exactness gates does the coordinator build a candidate and load one model process for matched A/B runs.

```text
Luna source audit (no model/GPU)
          ↓ find a math-preserving schedule candidate
Luna implements + focused tests in isolated source worktree
          ↓ sabotage-backed bitwise gate
Coordinator profiles/builds and A/B tests one model at a time
          ↓ keep only exact, faster, no-memory-growth candidate
Coordinator verifies or restores normal Studio service
```

## Profile facts and source touchpoints

- Source-matched profile: `spec/inkling-sampled-profile/evidence/direct-harness-profile-2026-11-29.md`.
- Primary kernel: `runtime/metal/kernels/common/moe_gguf_expert_tile.h`; M8 and M32 gate/up instantiations are in `runtime/metal/kernels/shared/moe_gguf.metal`.
- Existing tests: `dev/tests/engine/gguf_moe_test.mm` and companion Metal kernels. T1 must verify exact production kernel dispatch coverage before selecting a test seam.
- Build: source's Makefile; source worktree has an independent `build/`, no shared generated binary or metallib.
- Serving: Python `server.server` from the verified Splash bundle can take an explicit `--binary` path. Candidate and baseline are separate one-process runs; port 9321 is restored to the baseline after testing.

## Sequencing and dependencies

1. T1 Luna inspects current kernel/source/tests and proposes one scheduling/occupancy change with bitwise-preserving reasoning. No code, build, test, GPU, model, or port access.
2. Coordinator reviewed T1 and bounded T2 to one diagonal permutation experiment. Luna must first establish that the indirect grid dimensions can be read in Metal without ABI or scratch changes; otherwise T2 ends with no source edit.
3. T2 Luna implements one candidate and focused exactness test in a dedicated source worktree; coordinator owns `tasks.md` and merges the report only after independent review.
4. T3 coordinator runs the specific test, sabotage/failure check, relevant regression tests, and source build. Worker may run non-model unit tests only; no full model load.
5. T4 coordinator interleaves baseline/candidate direct-kernel profile and Studio benchmark runs, one model process at a time, recording `/usr/bin/time -l` footprint and exact identity. Reject on any exactness or memory failure.
6. T5 coordinator verifies candidate through Studio or restores the original 8 GiB service; commits each task separately and reports all remaining acceptance gaps.

## Risks and fallbacks

- A scheduling optimization can silently reorder the inner K reduction and change BF16 results. Any value difference rejects it, even if generated text looks similar.
- The direct harness uses top-k 20/top-p .95 when temperature is enabled; it is useful for kernel attribution, but only Studio top-k 50/top-p 1 runs establish the requested chat result.
- M8 decode and M32 prefill use different workload shapes. A candidate may improve one and slow the other; run both and the full acceptance matrix.
- The test may call a neighbor kernel instead of the changed pipeline. T1 and sabotage must prove the tested entry point fails when the production path is broken.
- A changed build ID, model hash, KV layout/format, expert cap, prompt-token count, or sampler invalidates the A/B.
- If no exact scheduling candidate exists, keep the shipped kernel and record the negative result; do not accept a quality trade.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Source/test audit | T1 |
| 2 One math-preserving candidate or documented no-go | T1, T2 |
| 3 Exactness + sabotage proof | T2, T3 |
| 4 Build and regression tests | T3 |
| 5 Matched A/B performance | T4 |
| 6 Reject invalid candidates | T3, T4 |
| 7 Studio acceptance or restore | T5 |

T3 offline compiler workaround: use Metal's runtime compiler with Metal 4.0 from a scratch-only native fixture. Inline the local headers and override just the GGUF expert functions in a separate Metal backend instance. Compare the same dispatch graph and BF16 result buffers against the shipped library, including a deliberate bad coordinate mapping, before timing. This is a synthetic screen and does not qualify the candidate for deployment.
