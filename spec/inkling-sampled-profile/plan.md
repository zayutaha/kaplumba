# Technical plan

## Architecture and data flow

Studio port 18821 forwards to Splash `serve-native` on port 9321. The service inherits env variables but the installed binary does not contain the repository's Rust profile switches. The matching Splash source checkout is available at `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`; its computed build ID matches the live `/status` build ID. It includes `dev/benchmarks/decode_profile.mm`, a direct harness that loads the production runtime and uses Metal dispatch attribution. Stop the serving model before running this harness, monitor the harness process against the 18 GiB live limit, then restart the exact 8 GiB service. The worker only inspects source and must not load a model or contact either port.

```text
Luna reads profiler source (no GPU/model)
          ↓ source match + harness gates
Coordinator stops Studio model and runs one direct profile process
          ↓ sampled decode + cold prefill dispatch attribution
Coordinator restores original 8 GiB service and Studio path
```

Use the source-matched `decode-profile` harness for attribution. Its sampling controls currently set top-k 20/top-p .95 when temperature is enabled, so it is not the exact benchmark sampler (top-k 50/top-p 1); do not use the generated text or harness wall rate to claim sampled-chat acceptance. Its captured per-dispatch GPU times answer which kernels dominate the exact source/runtime. The service's profiler environment switches were attempted and emitted no tables; record that as a negative result, not as a profile.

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
3. T2 coordinator uses the existing prebuilt `build/engine-tests/decode-profile` from the source-matching checkout. Get exact prompt token IDs through the existing gateway before stopping the server, then run the direct tool with `--kv-format bf16`, `--expert-memory 8G`, `--verify-rows auto`, one lane, and fixed seed. Run a short sampled decode profile and a separate one-shot 8K cold-prefill profile, sequentially with only one model process at any time; monitor `phys_footprint` and stop before 18 GiB.
4. T3 coordinator compares per-dispatch tables to existing whole-request timings, ranks follow-up experiments without asserting speedups, and amends a focused optimization spec before implementation.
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
