# Inkling sampled-path profile

## Goal

Identify the largest GPU and host-side time costs in the exact Inkling build currently served by Studio, for both sampled decode and cold prompt processing. Use the source-matched Splash profiling harness and controlled prompt tokens to select the next optimization target; make no serving behavior changes in this task.

## Non-goals / restrictions

- No model, sampler, answer quality, weights, KV precision/layout, expert-cache cap, service launcher, or Studio UI changes.
- Do not run llama.cpp, a second model, another model server, or any benchmark beside the single Splash engine.
- No external hardware, cloud, weight/KV quantization, or increased memory budget.
- Do not claim profiler wall time as normal chat speed if the selected profiler adds GPU waits or command submissions; label its distortion and use the already measured unprofiled baseline for speed.
- Keep the 8 GiB expert cache, 17 GiB process limit, 17,408 context, BF16 KV, verify rows auto, one request, and chat-state disk cache disabled.
- Treat source/profile output as evidence for choosing a separately specified implementation, not as permission to change kernel math here.

## Requirements

1. Audit repository profile hooks and the installed Splash source/build identity. Establish whether the installed native server supports env switches, and identify the direct source-matched harness for cold prefill and sampled decode. Do not start or contact the model from the worker.
2. Record exact model, layout, executable/build identity, serving arguments, prompt shape, cache state, seed, sampling settings, and footprint for coordinator-run profiles.
3. Capture one representative sampled decode profile and one cold-prefill profile with `dev/benchmarks/decode_profile.mm` from the source checkout whose computed build ID matches `/status`. Preserve exact model weights, BF16 KV, and 8 GiB expert cap. Use the harness only for attribution; its sampling limits and direct-runtime path must be stated, and its wall speed is not a Studio acceptance measurement.
4. Verify Studio and the 8 GiB service are restored after profiling; use unprofiled baseline values when discussing tok/s.
5. Recommend one highest-value follow-up candidate per decode and prefill, with exact source location, expected metric, precision risk, memory risk, and a separate spec boundary. Do not implement candidates in this task.

## Acceptance criteria

- The exact source checkout used to build the served binary is identified by matching its computed build ID to `/status`.
- Both direct profiling runs produce per-dispatch tables for the intended Inkling model; all identity and memory limits are recorded and profile timing is not conflated with production throughput.
- Studio is available at its original gateway and the model/KV/cache configuration is restored exactly.
- Any follow-up implementation receives its own focused spec before code changes.

## Open questions

None. The existing performance scope already fixes exact weights/KV, no quality loss, the 8 GiB cap, and the active 100 tok/s decode / 1,000 tok/s prefill targets.
