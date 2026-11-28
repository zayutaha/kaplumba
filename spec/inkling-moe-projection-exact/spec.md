# Exact Inkling MoE projection scheduling

## Goal

Improve the existing Splash MoE expert projection kernels that dominate Inkling's measured sampled decode and long-prompt prefill. Any kept change must preserve exact kernel outputs and sampling behavior, add no live scratch memory, improve a controlled end-to-end Studio measurement beyond the observed spread, and leave the full Studio path healthy.

## Non-goals / restrictions

- No change to model weights, GGUF packing, KV values/format/layout, logits, reduction order, sampler, prompt/cache semantics, answer quality, expert-cache cap, or public Studio behavior.
- No KV/weight quantization, changed numerical precision, speculative algorithm change, extra hardware, cloud, llama.cpp, or increase to the 17 GiB serving limit.
- Keep the 8 GiB expert cache; do not trade generation speed for memory by lowering it.
- No added Metal scratch or persistent memory. Candidate process peak footprint must not exceed the matched 8 GiB Studio baseline.
- Source of truth is the exact Splash source checkout whose computed build ID matched the installed Studio engine: `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` at `d40c250ff248938edebdb91fb6124514e32daeaa` when profiled. Work in an isolated worktree; do not edit the installed source tree or binary during implementation.
- Luna workers never load the full model, start services, or run full-model benchmarks. The coordinator owns all one-model-at-a-time A/B and deploy/restore checks.

## Requirements

1. Audit the exact profile evidence and source to identify the current M8 decode and M32 prefill MoE gate/up/down dispatches, their reduction order, instantiation points, and tests that really execute those kernels. T1 is read-only.
2. Empirically test at most one scheduling candidate: a bijective diagonal permutation of the existing 2D `(column tile, expert tile)` dispatch coordinates for M8 and M32. Preserve every output's K-step accumulation order and rounding exactly; add no scratch storage, launch, or persistent state. If Metal does not expose the actual indirect grid dimensions without an ABI or scratch change, or if exactness cannot be proved, make no code change and report the reason. This is a reversible hypothesis, not an expected win.
3. Add a targeted test that exercises the exact production M8/M32 pipeline names and compares outputs bit-for-bit against an independent reference or a captured baseline, covering the route/format/boundary cases the change affects. Prove the test can fail by sabotaging the changed path, observing a diagnosable failure, and reverting the sabotage.
4. Build the source-matched engine and run the focused kernel test suite plus relevant existing regression tests. Record commands, source build ID, and test results; do not claim unrelated tests cover this path.
5. Interleave baseline/candidate A/B runs with the same weights, model hash, seed, prompt tokens, temperature/top-p/top-k, BF16 KV, 8 GiB expert cap, verify policy, and context. First compare the direct source-matched M8/M32 profile; then run all agreed Studio sampled decode (prose/code/8K follow-up, 3 seeds) and cold prefill (1K/2K/8K/16K, 3 repeats) acceptance cases. Use the current baseline's spread; no single-run win counts.
6. Reject a candidate if any affected kernel output differs, any sampled Studio result changes quality/output distribution, peak physical footprint rises, cache identity/settings differ, or throughput fails to beat the baseline noise range. The candidate must improve an end-to-end metric; kernel-only speed is not enough.
7. Verify the normal Studio gateway and streaming/follow-up path with the candidate only after all gates pass. Otherwise restore the original 8 GiB binary/config and leave the UI unchanged.

## Acceptance criteria

- Exact output equality is demonstrated on the changed production kernel path, and its test fails under deliberate sabotage.
- All required engine regression tests pass.
- Candidate improves sampled decode and/or prefill beyond the baseline spread in matched Studio runs, with no regression in the other required workload, no physical-footprint increase, exact model/KV identity, and unchanged sampling.
- Studio passes a streamed chat, stop, and follow-up check on the candidate; original service can be restored without changing the launcher.
- No claim that the overall 100 tok/s / 1,000 tok/s goals are met unless every sample in `spec/inkling-performance-100tps` passes.
- A dispatch permutation is retained only if its measured gain beats baseline spread; a null or negative result means revert it and record the experiment.

## Open questions

None. The user confirmed exact weights/KV, no quality loss, the 8 GiB expert cap, the existing Studio UI, and the 100 tok/s sampled decode / 1,000 tok/s prefill acceptance targets.
