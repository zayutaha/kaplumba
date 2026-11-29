# Plan

## Architecture and flow

Use the existing Studio gateway and one Splash process. Restart the current engine with `KAPLUMBA_GPU_PROFILE=1` in its environment, submit unique-salt cold requests using the committed baseline prompt generator, collect the engine's per-kernel attribution, then stop it and relaunch the original packaged binary. No source or configuration changes are made.

```text
existing Inkling -> profile-enabled Splash -> 8K cold request -> 16K cold request
                                                   |                 |
                                                   +-- GPU timings --+
original packaged Splash restored -> Studio HTTP smoke check
```

## Touchpoints

- `spec/inkling-performance-100tps/bench/prefill_baseline.mjs`: existing prompt generation and throughput collection; run only the selected target sizes through a temporary Node harness or extend invocation flags without committing unrelated harness changes.
- `spec/inkling-prefill-profile/evidence/`: raw logs, status, footprint, and analysis.
- Active model/runtime: the existing resolved Inkling target at `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/`; launch exactly one process.

## Sequence

1. Record the existing build, status, and exact footprint.
2. Stop the running baseline process, launch the same server command with profiling environment enabled, and wait for its readiness.
3. Run unique-salt 8K and 16K cold requests sequentially; save full profile logs and request records.
4. Stop the profile process, restore the exact original binary/settings, and verify Studio HTTP 200.
5. Summarize top timed kernels and recommend a separate optimization spec; do not implement in this task.

## Risks and fallback

- Profiler output can perturb performance. Use it only to rank work and retain unprofiled baseline throughput as the acceptance reference.
- If the GPU profiler emits no kernel events or the profile build differs from the baseline, stop and record the limitation without interpreting timings.
- If profile startup fails, restore the baseline binary immediately.

## Requirement mapping

| Requirement | Task |
|---|---|
| 1 identity/settings/footprint | T1 |
| 2 8K/16K cold profile requests | T1 |
| 3 kernel and request records | T1 |
| 4 restore gateway/backend | T1 |
| 5 no profiler throughput claim | T1 |
