# Splash IQ3_S: sustained 42–47 tok/s through expert residency and read-ahead

Status: **specification authorized; implementation and acceptance pending**.
Date: 2026-11-03.

Parent: [`../splash-iq3-sustained-42-47tps/spec.md`](../splash-iq3-sustained-42-47tps/spec.md).
Related evidence: [`../splash-iq3-cache-split-42tps/`](../splash-iq3-cache-split-42tps/).

This spec retains the parent's model identity, exactness, hardware, memory,
swap, context and sustained acceptance requirements. It supersedes the
parent's fixed L1/L2 slot counts, cache allocation and restrictions that
limit improved prediction to the 47 path, and the later cache-split spec's
42-only scope and fixed table. Neither a particular cache policy nor a claim
that 42 is impossible is assumed. Superseded implementation prescriptions
are not permission to relax the retained requirements.

## Goal

On the existing 24 GiB M4 Pro and internal AP0512Z SSD, run the pinned IQ3_S
target and DFlash draft for single-user chat at a sustained **42 tok/s floor**
under the acceptance gate below, with **47 tok/s** as the conditional target.
Reduce expert source reads and the time their delivery delays execution by
measuring the critical path, improving residency and causal read-ahead, and,
where evidence supports it, increasing verified output per target pass.
Measured native throughput, exactness and process footprint decide success.

## Current evidence and limits

- The instrumented 128-output request in
  [`evidence/t0-existing-screen/`](evidence/t0-existing-screen/)
  reports 9.806 tok/s, 13,052.876 ms decode wall, 28,208,431,104 B
  demand-source bytes, 9,381 ms summed demand-batch elapsed and 9,693 ms
  summed host-step work, using per-request counter deltas. Batch and worker
  sums are not necessarily exposed wall time. It is a diagnostic screen, not
  a sustained result; physical SSD bytes and OS footprint were not proven by
  this receipt.
- GPU command duration can include the decode host-step spin while the CPU
  loads experts. Therefore the near-equality of GPU and wall timestamps does
  not prove that reads are hidden, establish useful GPU compute time, or
  imply a perfect-cache throughput ceiling. Nor may summed host-step work be
  blindly subtracted from wall time.
- The same screen already uses one-lane expert staging of 220,200,960 B, a
  9,425,928,192 B expert arena and 4,385 slots. Its staging saving cannot be
  counted again. The four-lane comparison had a smaller arena and fewer slots,
  so its speed difference is not an isolated staging measurement. The 16 MiB
  PLE setting was refused; a 263 MB saving is unproven.
- A short same-budget replay found the 60-L1/global-L2 split slightly worse
  than the current policy and optimized per-layout splits only about 1–2%
  better against the current cache across short traces. Those are simulated
  source-payload bytes, not physical traffic or throughput. The separate
  13.185 GB arena needs about 3.759 GB of growth against 2.874 GB reported
  governor headroom in the recorded run; it is not memory-approved.
- At the user's **assumed**, not newly measured, 4.8 GB/s, 128 outputs allow
  14.63 GB at 42 tok/s or 13.07 GB at 47 before any extra time. These are
  conditional physical-I/O planning bounds, not limits on source-byte
  counters or proof of throughput. All physical reads, including speculation,
  padding and retries, count; actual end-to-end timing is authoritative.

## Restrictions and non-goals

- Keep the pinned IQ3_S shards, DFlash draft and tokenizer; no smaller model,
  re-quantization, router changes, extra KV quantization, n-gram shard, extra
  hardware, external storage, multi-user batching or product/engine Python.
- Preserve greedy token IDs against the same INT8-KV target-only reference;
  sampled decoding must satisfy the parent's distribution-exact R3 and
  T7.4c maximum-row guard. Prediction affects timing/residency only.
- Keep INT8 KV as explicitly authorized by the parent and FP32 recurrent
  state. Preserve the 8,192-token total context and the existing prefill
  scratch constraints: online-softmax attention, no quadratic score matrix,
  fixed explicitly owned scratch, and measured prefill memory.
- Do not disable the live 18 GiB process guard, exceed 17.5 GiB total
  model-attributable OS `phys_footprint`, grow host swap in scored runs, or
  run more than one model process. Count helper processes and all allocations.
- Use only the internal SSD. Keep 4.8 GB/s as a planning assumption; do not
  run a new standalone extent benchmark. No model download into the repo.
- Never use future route/token knowledge in the live path. Oracle results are
  offline bounds only. No assumed reclaim from accounting reserves, and no
  freeing live state or changing prompt persistence without an approved spec
  amendment.
- A 128-token run, simulated demand, summed callback times, RSS, or an
  unvalidated telemetry zero is not an acceptance result.

## Requirements

### R1 — Pin and attribute the current execution

Pin source commit, binary/metallib hashes, model/draft/tokenizer identities,
launch environment and device. Report per-request **deltas** for tokens,
decode wall, actual target passes, accepted draft tokens, demand and
speculative source bytes, cache residency/hits, host-step timing and process
footprint. Attribute useful GPU execution, host/read wait and overlap using
correlated timestamps or a documented control that distinguishes spin from
useful work. State instrumentation overhead and missing data; do not sum
overlapping intervals as exposed time. Obtain OS physical-I/O and footprint
evidence with a documented scope and validity; when unavailable report it as
unavailable, not zero. Missing data blocks the corresponding attribution or
physical-I/O completion claim, while independent work and alternative
measurement methods may continue. Preserve raw counters and the calculation.

### R2 — Measure feasible cache and memory bounds

Account per-layout slots, alignment, block identity, leases and the 512-slot
minimum for each fully resident single-block layout. Capture complete real
routes and predictor events on held-out prompts and contexts; validate PID,
counts, tokens, end markers and truncation. Compare candidate policies with
the current allocation at equal **actual arena bytes**, including padding;
separately report already-resident, source-ready and late predictions. Use a
clearly labeled offline ideal-future-knowledge bound to assess the best
possible residency under each measured budget; it is never a live algorithm.
Evaluate memory savings only against actual physical allocations and both
prefill and decode peaks, including restore for later prompts and staging-lane
versus batch/verify-width safety. Do not approve growth on arithmetic alone.

### R2b — Test the cached-only draft hypothesis observationally

Add a disabled-by-default, bounded diagnostic for an explicit comma-separated
sample of decode MoE blocks that uses completed target MoE
expert outputs and routing-time resident flags to measure the local contribution
of missing experts. The target must still execute every selected expert and emit
exactly its normal output. The diagnostic may estimate dropping missing expert
contributions for draft research only; it must not change routing, target state,
verification, sampling or emitted tokens. It must not add per-block host
callbacks to the target decode graph. Record per-request, per-block and
active-row identity; separate undefined zero norms from valid values. Measure
local error relative to both the full weighted MoE output and the residual-plus-
MoE output. This is not a model-level draft, token agreement or speed claim.
Close this diagnostic only after synthetic oracle and failure probes, native
trace completeness for the selected blocks, and on/off greedy token-ID parity.
The sampled results do not establish model-wide behavior and must not be
extrapolated without a separately justified sampling design. A future cached-only
draft requires a separately specified exact-verification design and measured memory,
causality, rollback, acceptance and sampled-distribution gates.

### R3 — Reduce reads and expose less wait

Use held-out evidence to select an exact resident-cache and causal read-ahead
design. Demand reads take priority; speculative work is byte-bounded,
cancelable or safely discardable, and cannot indefinitely delay demand. Track
readiness at the actual deadline, useful/unused predictions, bytes and retries.
An expert remains identified by its block and layout; payloads and leases must
remain correct across hits, eviction, concurrent reads, failed I/O, reset and
later prompts. Reuse existing memory where safe and account any extra staging,
metadata and helper footprint. Larger arenas require the full R2/R6 live
memory gate. If an approach cannot meet its measured gate, record the failure
and investigate another approach within these restrictions.

- **Opt-in learned call-level predictor (T8 amendment).** The frozen
  `cold-score-v1` checkpoint is admitted only through a new, disabled-by-default
  call-level path. Its feature is the per-expert maximum across exactly the
  eight target-router score rows for the producing block, matching the frozen
  training exporter; its output is a softmax probability over the pre-route
  eligible experts using the frozen block/expert bias and alpha, with fixed
  `p >= 0.05`. (Amended by T8a: the trainer and locked evaluator both use a
  softmax over the eligible set, and every reported offline number is
  softmax-based; this paragraph previously said "sigmoid".) The model may nominate
  reads only for the next demand block, after filtering experts resident,
  in-flight, or already planned at that pre-route boundary. It must preserve
  authoritative target routing and its output exactly. It is unsupported for
  any geometry other than eight score rows, any row/shape ambiguity, absent or
  mismatched checkpoint identity, or incomplete masks; those cases must use
  the existing policy without learned admission. This mode is speculative and
  is not enabled by default or a throughput claim.

### R4 — Improve verified tokens per target pass

Where R1–R3 show it is a material lever, evaluate draft/verification width or
acceptance changes using actual accepted outputs, passes, source and physical
bytes, GPU/host timing and footprint together. Retain the exact verification
and sampled maximum-row safeguards. Never infer end-to-end speed from
acceptance rate or a kernel timing alone. Compare any traffic increase with
end-to-end latency and all memory/physical-I/O constraints; a candidate that
lowers exactness or violates those constraints fails regardless of acceptance.

### R5 — Sustained throughput and exactness

Use native `/status` request deltas, `decode_output_tokens / decode_wall_ms`,
excluding TTFT. Test C0/C1/C2/C3 at prompt lengths 128/1,024/4,096/7,168,
each in greedy and sampled mode with at least 1,024 generated tokens; C3 must
generate exactly 1,024 to stay within 8,192 total. Use at least three
representative prompts. Run three 4,096-token greedy burns each for C0 and C1, and a
separate 8,192-prompt + 1-token max-prefill memory/TTFT run. Reject early
termination below the required actual output count.

For each C cell and burn, use three repeats: the **42 gate** is median
≥42.0 tok/s and every run ≥41.5; 256-token windows with 50% overlap must each
be ≥90% of that run's median and the last ≥95% of the first. The **47 target**
is median ≥47.0 and each run ≥46.0 in C0/C0s/C1/C1s and the median of all
eight C-cell medians; long-context 47 claims additionally require the
parent's measured envelope/device/memory gates. If 47 does not pass, report
the measured reason; 42 remains required. Report TTFT separately, cold/warm,
inter-token gap distribution, thermal state and physical I/O. Interleave A/B
comparisons; report medians and spread.

The earlier interim 15 tok/s milestone remains a diagnostic milestone, not a
replacement for the 42/47 gates: three ≥1,024-output greedy runs with median
≥15.0 and each ≥14.5, greedy ID parity, guard enabled and no swap growth.

### R6 — Memory, correctness and lifecycle

In every scored run measure total model-attributable OS `phys_footprint`
≤17.5 GiB via `/usr/bin/time -l` or `footprint`, with the live 18 GiB guard
enabled and zero host swap growth. For helpers, measure concurrently
aggregated footprint with a documented OS method, rather than summing
independent process peaks or measuring only a wrapper. Collect a run-scoped
swap series and its peak as well as before/after values; document the source,
sampling interval and visibility limits, and use cumulative OS swap counters
where available. Measure prefill peaks at 1,024, 2,048 and 8,192 prompt tokens,
decode, maximum context and a later prompt after scratch restoration. Keep the parent's
prefill ≤17.996 GB and decode ≤18.75 GB engine-plan caps in addition to OS and
live limits. Direct launch; engine lock serializes model loads and exit 75
means busy. Correctness covers cache hit/miss, wrong/late prediction,
eviction, read failure, cancellation, stale handles, and prompt restoration.
Acceptance uses greedy ID parity and the parent's sampled distribution gate;
prove test sensitivity by fail-first sabotage as required by AGENTS.md.

### R7 — Delivery and evidence

Integrate any winning path into native single-user chat/WebUI with bounded
memory and a safe fallback. Record exact commands, commit/build identities,
raw status and traces, measured counter validity, footprint/swap, cold/warm
results, negative experiments and limitations. Validate the final integrated
chat/WebUI path and its exact binary/configuration against the same acceptance
gates; remeasure affected evidence if integration changes either. Update the task checklist and
implementation notes after each step and commit each completed task. The user
has requested this specification; code implementation is a separate step.

## Acceptance criteria

1. R1 attribution is reproducible and distinguishes GPU spin from useful work;
   missing physical I/O or wait attribution is marked invalid and cannot
   satisfy the corresponding completed-measurement gate.
2. R2 uses complete held-out traces, equal actual arena-byte comparators,
   correct layout minima and a documented offline ideal bound; any claimed
   memory saving is physically measured and safe across prompt restoration.
3. R3/R4 candidate behavior is causal, bounded, byte-accounted and exact;
   the selected implementation and fallback have passed the specified tests.
   For the learned T8 path, offline/runtime feature parity is exact for all
   eight rows; identity mismatch, unsupported geometry and incomplete masks
   fail closed to the existing policy; active demand masks and resident,
   in-flight and prior-plan filtering are verified before speculative reads.
4. Every R5 C cell and burn passes the 42 gate, rolling windows, exactness and
   R6 memory/swap rules. The 47 target is separately demonstrated or reported
   as unmet with evidence; it is never inferred from a projection.
5. The interim 15 milestone, max-prefill measurement and required raw
   evidence pass; the winning path is usable in native chat/WebUI.

## Open questions

No unresolved user-scope questions. Empirical questions remain for the
planned work: the true exposed wait and physical I/O, feasible memory and
ideal-cache bounds, predictor quality, safe overlap and draft-width economics.
They are measurement gates, not assumed answers or permission to relax the
42 floor, exactness or memory constraints.
