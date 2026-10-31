# Technical plan: Splash pure-decode 30 tok/s research

## Architecture and data flow

Use the actual Splash deployment and checkpoint identified at runtime. A sampled chat prompt feeds prefill, then ordinary one-token-at-a-time decode: model state → attention and shared layers → router → resident or fetched expert execution → logits → top-k/top-p sampler → next token. Trace the time and bytes along that path while preserving ordering, RNG and outputs. Measure uninstrumented end-to-end separately from diagnostic runs; interleaved A/B tests use identical prompts, seeds, flags, initialization and cache conditions. Profile overlap on the critical path rather than adding all phase durations.

## Touchpoints and present evidence

- `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb`: generates synthetic routes, assumes 70 ms/token, and prefetches the already-known next route. Its results are simulations, not live runtime throughput or cache acceptance.
- `spec/splash-expert-cache-99-research/tools/verify_acceptance_parity.rb`: replays recorded routes with next-route lookahead and the same assumed token duration; do not treat its hit table as a live acceptance result. Audit parity evidence independently before relying on it.
- `spec/splash-expert-cache-99-research/evidence/t5-runtime-integration.md`: records source `/private/tmp/splash-t10a-slot-trace`, binary `/private/tmp/splash-t10c-buffer-build/splash`, predictor and candidate flags. Both source and binary existed when this plan was drafted; `/private/tmp` is ephemeral. Verify hashes, repository status, source/binary provenance, checkpoint and runtime actually used before a run. The source's `runtime/model/ExpertStore.cpp` is a cache-admission lead, not evidence of a decode bottleneck.
- Inspect the identified Splash source to map real attention, experts, sampler, GPU submission and I/O modules before choosing instrumentation or prototypes; do not presume Kaplumba engine measurements apply to Splash. Record actual paths and entry points in research evidence.
- Store reproducible research evidence under this spec: commands, binary and model identity, environment, raw token timestamps and IDs, profiler metadata, counters, guard and swap evidence, candidate diffs and conclusions. Avoid committing model weights, secrets, or huge generated datasets. Document external artifact paths and hashes.

## Benchmark and measurement design

Construct a chat-only matrix covering each context checkpoint and output length. The start context for an output is chosen so its measured 128-token windows span or start near the desired checkpoint while their final token never exceeds 16,384 total tokens; report actual starting and ending contexts per window. Use at least three recorded chat prompts and fixed seeds, with comparable prompts and matching baseline/candidate inputs. Record setup and warm/cold cache policy; benchmark ordinary interactive behavior, including cache misses, without oracle prefetch. Capture time before each window and after 128th sampled token, including actual synchronization needed to observe completion. Record TTFT and prefill separately, and distinguish process warmup from the first decode window. State how early EOS and partial windows were handled; do not substitute silently.

First collect uninstrumented baseline, then diagnostic profiles, and remeasure without profiling. Baseline and experiment comparisons use interleaved A/B/A/B, at least three paired trials, medians and ranges, per-window minimum, full raw results, and A/A noise checks. Do not promote effects within noise. Device timing and host timing are separately labeled. Pin sampling settings and all other relevant options, record exact generated tokens and seed; report phase and physical I/O counters unavailable rather than fabricate a proxy. Use `/usr/bin/time -l` physical footprint and separately monitor the mandatory guard and host swap; report limitations of system-wide swap counters.

For attribution, collect per-layer/expert read demand, ready hits, misses, late prefetch, observed read bytes and blocked waits, GPU command/kernel durations, CPU encode/dispatch and synchronization, attention, sampler, and memory traffic as supported. Validate timestamps and counters using small, reversible fail-first changes and confirm an intentional slowdown and cache miss are visible without disabling the path under test. Bound observer effect with matched uninstrumented runs. Avoid claiming causal bottlenecks from correlation alone.

## Interfaces, sequencing and risks

1. **T1 → T2:** verify actual runtime/model and prior receipts; create reproducible identity and audit. Never assume the old temporary binary corresponds to the source.
2. **T2 → T3:** build and validate measurement, matrix and correctness checks before interpreting a baseline. Ensure 16K is total context, not 16K prompt plus 4K unbounded generation.
3. **T3 → T4:** measure live baseline, guard and cache/I/O; profile representative checkpoints and determine the critical path. Retain raw data and overhead.
4. **T4 → T5:** rank measured opportunities; test isolated reversible ideas with fail-first correctness and interleaved comparisons. Evaluate combinations, because overlapping savings do not simply add.
5. **T5 → T6:** write an implementation-ready follow-on plan and honest budget; do not ship the prototypes. If 30 tok/s remains unproven, document the remaining gap and concrete next experiments rather than declaring success or inventing a ceiling.

## Decision gate: is implementation worth it?

For each candidate, compare its interleaved, uninstrumented end-to-end speed against the unchanged live baseline at representative context depths, including long context, and report per-window results, repeatability and A/A noise. Require a repeatable improvement exceeding measured noise, matching seeded tokens and routes, and compliance with memory and swap limits before calling it an implementation candidate. Then estimate engineering effort, code complexity, operational and regression risk, and any effect on prefill and chat responsiveness. Weigh these against absolute milliseconds saved per token and impact on the 30 tok/s target; do not invent a universal percentage cutoff.

Build a combined time budget from measured critical-path effects, not a simple sum of gains from overlapping experiments. Test compatible combinations when practical; otherwise explicitly flag their unverified interaction and the uncertainty of the projection. A recommendation to implement must name the evidence, cost, risks, remaining work and a defensible path to 33.33 ms per token across the required contexts. If the result is too small, noisy, incompatible or expensive, reject or revise the candidate. If a key measurement or interaction is missing, specify the smallest experiment that would change the decision. Do not guarantee that 30 tok/s is achievable without proving it.

Risks include ephemeral source and binary, unverifiable binary provenance, I/O attribution obscured by OS cache, profiling perturbation, temperature and memory variability, cache warmup dependence, long-context attention cost, sampled-output drift and interacting candidates. If artifacts are missing, locate the actual runtime or reconstruct from known source with provenance; if counters are unavailable use controlled tests and label their limitations. Never bypass the guard or report theoretical bandwidth as achieved speed. Changes adopting external kernel ideas require the reference review and attribution in AGENTS.md §7.

## Requirement → tasks

| Requirement | Tasks |
|---|---|
| R1 | T1, T2, T3 |
| R2 | T2, T3, T5, T6 |
| R3 | T2, T3, T5 |
| R4 | T3, T4 |
| R5 | T4, T5, T6 |
| R6 | T2, T5 |
| R7 | T4, T5, T6 |
| R8 | T4, T5, T6 |
