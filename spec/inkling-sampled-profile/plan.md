# Technical plan

## Architecture and data flow

The Studio gateway on port 18821 forwards to the only Splash model process on port 9321. Profile environment variables must be present in the engine process before it starts, so the coordinator must use the already validated temporary direct restart path and restore the exact 8 GiB command afterward. The worker only inspects source and documents switches; it must not load a model or contact either port.

```text
Luna reads profiler source (no GPU/model)
          ↓ report supported switches + overhead
Coordinator restarts same one engine with profile env
          ↓ sampled decode + cold prefill evidence
Coordinator restores original 8 GiB service and Studio path
```

Use coarse decode timeline or step profile only after the audit explains which one captures production sampled decode and how it perturbs the route. Use the existing GPU profile for prefill; do not infer tok/s from an instrumented wall time when instrumentation inserts waits.

## File/module touchpoints

- `crates/engine/src/decode_profile.rs`: sampled decode profile modes, warm-up, timeline reporting, and overhead.
- `crates/engine/src/model.rs`: profile activation gates and prefill GPU report.
- `crates/engine/tests/gpu_profile_decode_gate.rs`: guard against silently profiling only prefill when decode is requested.
- `spec/inkling-performance-100tps/evidence/`: existing unprofiled controlled baseline.
- `spec/inkling-sampled-profile/evidence/`: profile output, request inputs, environment, identity, and footprint.
- Installed Splash service under `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/`: temporary runtime only; do not edit installed files.

## Sequencing and dependencies

1. T1 Luna audits repository hooks, outputs, and profiler distortion; read-only, no model/GPU.
2. Coordinator reviews T1 before selecting env vars; snapshot identity and temporary restore command already documented in `spec/inkling-expert-offload-sweep/implementation_notes.md`.
3. T2 coordinator verifies that the installed binary supports those hooks, then runs one sampled decode case and one unique-salt cold prefill case, one model at a time. If hooks are absent, save the failed report attempts, available native counters, and exact runtime identity; do not invent attribution.
4. T3 coordinator compares valid reports or negative support evidence to the unprofiled baseline and defines a separately scoped next step; do not implement changes in this spec.
5. T4 restore and verify Studio, model identity, KV precision, expert cap, and port state.

## Risks and fallbacks

- Kernel-level decode profiling may serialize the hot path. If so, use only for attribution and quote unprofiled rates from the existing baseline.
- A profile gate may target prefill but not decode; worker must state the exact gate and required environment variables.
- Direct startup or environment inheritance may differ from assumptions; if profile env cannot reach the engine without editing persistent launcher config, stop before making persistent changes and report the blocker.
- A different loaded model/build/KV identity invalidates comparison; restore and abort.
- Profiling plus a 16K prompt may approach the live memory limit. Start with 8K unless source/runtime counters establish safe room; no test may disable the 18 GiB guard or increase the 17 GiB service limit.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Profiler source audit | T1 |
| 2 Exact run metadata | T2 |
| 3 Decode/prefill attribution | T1, T2, T3 |
| 4 Restore and baseline comparison | T4 |
| 5 Candidate recommendations and separate specs | T3 |
