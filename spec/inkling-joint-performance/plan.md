# Plan

## Architecture and data flow

Measure the existing Studio-to-Splash contract. Follow the unchanged weights from local source files through resident file and anonymous pages, GPU expert kernels and sampled verify. Attribute each allocation and copy once. Derive the minimum byte traffic and critical-path time for candidate designs, then choose the highest-information falsification experiment.

## Touchpoints

- `spec/inkling-performance-100tps/` holds baseline benchmarks and reusable harnesses.
- `spec/inkling-prefill-profile/`, `spec/inkling-m64-prefill-probe/`, `spec/inkling-expert-offload-sweep/` and `spec/inkling-memory-trim/` hold measured profiles, exactness probes, and failed memory/speed combinations.
- Splash source at `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` is read-only during T1. Inspect source for expert geometry, decode verify, prefill dispatch, file backing and memory accounting. Read kernel references before any later kernel change.
- T1 output is `feasibility.md` in this folder. Later code-touching tasks will identify precise source files and interface changes before implementation.

## Sequence and risks

T1 has no inference dependency. A Luna worker surveys and quantifies bounds. The coordinator independently checks the report, scopes T2 from the strongest testable candidate, and implements or delegates isolated steps only after recording the test and failure thresholds. T-final runs the full joint gate. Avoid work that simply repeats smaller fixed expert arenas or relocates counted RAM into the OS file cache. Benchmark changes directly with the one-model lock and standard memory guard. A ceiling for one memory path is insufficient to establish infeasibility for all paths.

### T2a isolated route instrumentation

Use a detached Splash worktree and an explicit diagnostic environment switch, inactive by default. At the first load round after the GPU tile descriptors are available, observe the ordered unique routed expert IDs and the subset missing before slot claims. Include phase, shared weight block index, monotonic sequence and row count. Emit one parseable record per load on a separate diagnostic line. Keep source off the prompt, token, weight and state payloads. Preserve production loading, GPU work, requests and outputs. Reuse current host rendezvous so tracing adds no GPU synchronization. Trace-on timings are attribution only.

Implement in `runtime/model/ExpertStore.cpp`, where `Impl::load` already calls `Impl::route` under the store lock. Use existing phase counters for source-byte deltas in the subsequent workload collection. A synthetic `expert_store_test` can exercise real host routing against the prior shipped metallib without loading a model. Verify trace-off silence, trace-on parseability, stable sequence per store and exact route/miss subset relation. Intentionally corrupt a trace event and require the verifier to identify it, then restore and rerun. Record equivalent fixture outcomes with trace off and on. The worker edits the isolated Splash checkout and produces a patch and handover for the coordinator. The live engine test requires an authorized one-engine window.

### T2b request replay and decision

Collect one matched cold long prompt and the existing seeded one-lane decode cases in an isolated engine. Align trace streams to response boundaries and record verify yield and source bytes from existing metrics. Replay whole-expert residency and forecast late reads with the measured decode sized I/O timings. A useful design keeps total observed memory plus uncertainty within budget and leaves less exposed I/O than the measured cycle's remaining time. This separates traffic avoided by retention from traffic delivered early by overlap.

The user explicitly approved one brief idle stop/restart of the engine to capture representative real routes. Keep the Studio gateway and its configuration running unchanged. Use one model process at a time, direct to a local diagnostic port when the shared service port is occupied, and restore the exact installed binary and arguments before considering the window closed. This exception permits diagnostic capture; it does not qualify a candidate or waive the end-to-end memory and timing criteria.

The first representative capture (1K, 8K, 16K cold prefill plus one 8K seeded prime/follow-up) is retained in `evidence/live-route-trace-20261130/`. Its native-process status samples do not contain per-sample KV allocation and do not include the API/gateway footprints or attributed file-cache pages. It therefore cannot establish the active whole-stack non-KV bound. Route events show which experts missed but have no per-expert read-completion timestamps, so replay misses are not late-I/O measurements. T2b remains open until these gaps and the remaining agreed repeats/cases are closed.

An offline policy screen is in `spec/inkling-expert-policy-options/`. At 3.3 GB it tested stage-aware LRU, equal per-layer LRU and past-only hot pins; none has a predicted miss-byte proxy compatible with 100 tok/s on the captured follow-up. No candidate throughput was measured. The screen is a no-go for those policies, not for every possible design. Any new policy needs real per-layer read completion, whole-stack memory attribution and exact sampled-output tests before acceptance.

Offline preparation uses `replay_routes.rb`. It accepts a complete, attributed trace for one store, an optional scored sequence range, a map of native and prepared bytes per block, and an expert-residency budget separate from staging. Replay starts empty and warms from earlier events in the same capture. At each layer application determine all hits before claiming space, protect the full routed set until the application completes, and evict older unprotected experts by recency. Report expert-byte proxies and miss-stage histograms by phase, with no claim about physical reads, causal prefetch, or throughput. A stage whose routed set exceeds the budget makes this specific residency model infeasible. Use a synthetic trace to test sequence continuity, mixed slot sizes, simultaneous routes, and miss accounting before any model run.

## Mapping

| Requirement | Tasks |
| --- | --- |
| 1 speed | T1 budgets, T2 probes, T-final |
| 2 active stack memory | T1 measurement design, T2 probes, T-final |
| 3 exactness | T1 gate design, T2 probes, T-final |
| 4 isolated Luna and Studio integration | T1, T2, T-final |
