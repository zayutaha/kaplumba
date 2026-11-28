# Inkling sampled-path profile

## Goal

Identify the largest GPU and host-side time costs in the exact Inkling build currently served by Studio, for both sampled decode and cold prompt processing. Use existing profiling hooks and controlled prompts to select the next optimization target; make no serving behavior changes in this task.

## Non-goals / restrictions

- No model, sampler, answer quality, weights, KV precision/layout, expert-cache cap, service launcher, or Studio UI changes.
- Do not run llama.cpp, a second model, another model server, or any benchmark beside the single Splash engine.
- No external hardware, cloud, weight/KV quantization, or increased memory budget.
- Do not claim profiler wall time as normal chat speed if the selected profiler adds GPU waits or command submissions; label its distortion and use the already measured unprofiled baseline for speed.
- Keep the 8 GiB expert cache, 17 GiB process limit, 17,408 context, BF16 KV, verify rows auto, one request, and chat-state disk cache disabled.
- Treat source/profile output as evidence for choosing a separately specified implementation, not as permission to change kernel math here.

## Requirements

1. Audit existing profile switches and reports in repository source, then verify whether the installed Studio-serving engine actually contains and emits them. Establish which switch measures cold prefill, which measures sampled decode, and the observer overhead of each. Do not start or contact the model from the worker.
2. Record exact model, layout, executable/build identity, serving arguments, prompt shape, cache state, seed, sampling settings, and footprint for coordinator-run profiles.
3. Attempt one representative sampled decode profile and one cold-prefill profile using existing instrumentation. If the installed engine supports them, report host encode/wait, GPU span/own time, per-kernel shares where valid, and profile-specific wall distortion. If unsupported, record the direct negative evidence and use only serving-runtime counters already available; do not treat missing report output as a profile.
4. Verify Studio and the 8 GiB service are restored after profiling; use unprofiled baseline values when discussing tok/s.
5. Recommend one highest-value follow-up candidate per decode and prefill, with exact source location, expected metric, precision risk, memory risk, and a separate spec boundary. Do not implement candidates in this task.

## Acceptance criteria

- Profile instrumentation is grounded in source and verified against the installed serving binary. Captured reports include enough metadata to distinguish model/profile settings and do not conflate profiler timing with production throughput; if the server build has no hooks, the absence is demonstrated and documented.
- Studio is available at its original gateway and the model/KV/cache configuration is restored exactly.
- Any follow-up implementation receives its own focused spec before code changes.

## Open questions

None. The existing performance scope already fixes exact weights/KV, no quality loss, the 8 GiB cap, and the active 100 tok/s decode / 1,000 tok/s prefill targets.
