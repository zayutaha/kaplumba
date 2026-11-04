# Plan: remove expert-read stalls under the existing memory limit

Implements [`spec.md`](spec.md). The critical path is attribution → feasible
read/cache bound → causal read-ahead and retention → native measurement.
Speculative-width work is pursued when actual passes, acceptance and traffic
show leverage. The current Splash checkout is `/private/tmp/splash-s2-integrated`
at `4136bcc42096824c5df0993e49187418beda61f6` as inspected on 2026-11-03;
pin the actual source and binary used in every receipt. The checkout is
temporary: verify it exists and retain commits/evidence before relying on it.

## Architecture and data flow

```text
current block input -> causal predictor -> bounded speculative queue -> staging
actual router result -> resident lookup -> ready resident slot -> compute
                         | miss -> join ready/in-flight read or demand-priority read
                         |       -> staging -> GPU repack -> publish leased slot
                         + wrong/late prediction -> discard safely and account bytes
```

Predicted routes from the current block input are *predictions* of a later
block, not its actual router output. Actual routing and verified output remain
authoritative. Each key includes block, expert and layout; matching expert IDs
from different blocks do not identify the same payload. One layout arena can
serve its blocks using the existing block slot tables, but slot ownership,
generation and GPU/read leases must prevent stale references. There is no
required L1/L2 partition. A selected policy may retain the current per-layout
`SlotRecycler`, add a tier, or use another exact policy only after equal-byte,
held-out evidence and the memory gate.

The current ahead path uses bounded existing staging and the shared
`SsdReaders` queue. First quantify how often predictions are available before
demand, their physical/source cost, and where current staging or queueing
serializes progress. Any deeper pipeline must own a fixed, explicitly bounded
set of staging regions and read leases; a region cannot be reused until reads
and GPU consumers finish. Admission reserves capacity for demand. A wrong,
late, cancelled, failed or partial speculative read cannot publish a partial
expert or block a later demand indefinitely. Count every source/physical byte
including wrong predictions and retries, and separately measure overhead with
all optional tracing disabled.

## Measurement and decision gates

1. **Attribution (T0–T2b).** Freeze current model, checkpoint, binary,
   environment, launch profile and prompt. Capture native status before and
   after each request and calculate all cumulative counters as deltas. Build a
   correlated timeline spanning GPU work, host-step ready/pickup/done/resume,
   demand batches and read-ahead readiness, keyed to the same process/cycle.
   Implement validity-qualified attribution first (T2a), then measure timestamp
   overhead with trace-off interleaved screens (T2b). Do not
   infer GPU work from `GPUEndTime - GPUStartTime`: the backend reports a
   command span that can contain the awake spin and deferred host work can
   overlap useful GPU work. Dispatch profiling omits host-step round trips;
   do not use it alone to characterize normal event execution. An idle/spin
   control is diagnostic and can alter clocks; compare wall and output as
   well as GPU timing. Check for gaps, overlaps, dropped records and clock
   domain assumptions; emit invalid rather than invented intervals. Identify
   a documented OS physical-I/O method and its scope; if unavailable, keep
   physical bytes invalid and identify a concrete measurement path.
2. **Residency and memory (T3a–T5).** Update the predictor/route join validator
   for decode trace schema 2 and the explicitly bounded 2 GiB captures before
   validating new data. Then collect complete same-process
   real route, slot, token, cycle and predictor traces for a bounded set of
   representative and independent held-out prompts (≥1,024 outputs), with
   explicit per-file limits and validators. Capture the full required
   context/mode trace coverage before acceptance, not before initial candidate
   work. Check disk space, stream and validate captures sequentially, retain
   reproducible evidence and reclaim only this task's temporary data safely.
   Replay current versus candidate policy at equal actual arena bytes, real
   geometry, single-block 512 minima and explicit startup/prefill seeding.
   A clairvoyant optimum is an upper bound only if the algorithm and constraints
   prove optimality; otherwise label it an oracle heuristic. Never execute it
   live. Reconcile logical payload, aligned source I/O, speculative bytes and
   OS physical bytes; do not compare one as another. Audit actual owned memory
   across prefill, decode and a later prompt, with OS footprint and swap.
   Select a policy/pipeline only when held-out demand and deadline evidence
   indicate a material path toward 42–47; a negative or insufficient bound
   redirects work to a different residency, overlap or verified-token design.
3. **Pipeline/cache candidate (T6–T9).** Record the selected design and amend
   the spec/plan/tasks first if it changes scope. Implement one small task at
   a time: bounded storage and ownership, demand admission/cancellation, then
   one evidence-selected policy or predictor. Use fixtures and fault injection
   before loading a model. A cache-growth candidate can be implemented disabled
   and subjected to a controlled memory-only run with the live 18 GiB guard;
   approve it for scored runs only after exact planner accounting and the live
   R6 OS-footprint, swap and restore gates pass. Preserve the
   existing profile as fallback until candidate exactness and native timing
   pass. Run short native screens for causality and direction, with interleaved
   comparisons and before/after counter deltas, followed by 1,024-output
   screens before selecting a profile. Compare useful and wasted reads,
   deadline misses, decode rate, TTFT, swap and footprint together.
4. **Verified output (T10).** Compare causal draft/verify configurations only
   when attribution or traffic math shows they may remove material target
   passes. Count *actual* output tokens per target pass and physical rows, not
   only draft acceptance. A wider path must preserve the existing sampled
   pre-draw maximum-row rule, target-only fallback and exact verification.
5. **Acceptance (T11–T13).** Establish greedy ID parity and the inherited
   sampled distribution gate, then run R5/R6's complete context/mode matrix,
   4,096-output burns, max-prefill and later-prompt restore. Native per-request
   deltas and OS physical footprint decide; record TTFT separately. Integrate
   the winning profile into native chat/WebUI after candidate gates pass and
   rerun any acceptance evidence affected by the final binary/configuration.

The 4.8 GB/s figure is a user's planning assumption. For 128 outputs the raw
3.048 s / 2.723 s wall budgets correspond to 14.63 / 13.07 GB of *total
physical reads*, only if that sustained rate applies; speculation, retries
and amplification consume the same budget. Source-byte counters are not OS
physical bytes. Treat these numbers as direction screens, not a substitute
for live evidence or an instruction to run a new standalone SSD benchmark.

## Cached-only draft local-error gate (R2b)

The optional diagnostic observes, but does not alter, the current target path.
After MoE expert projections finish and before the existing combine dispatch, use
the grouped output, route-to-group indices, router weights and the residency bit
captured in each tile at routing time. For each selected anchor row, compute the
full weighted sum and the contribution from routes whose tiles were not resident;
include the shared expert as the grouping describes. Compare the missing-vector
norm with both full MoE and residual-plus-MoE norms, using the target's BF16
inputs and double-precision accumulation. Record finite scalars, zero-denominator
validity flags, block/request/cycle/row identities, and a bounded trace footer.
No approximation is fed back into the model. A local contribution ratio is not
proof of a viable multi-layer draft or exactness.

T3c1 builds a separately tested, pure CPU math oracle. The first T3c2 live
integration used a host callback to read completed expert buffers; the callback
pushed the verify graph over Metal's 512-command-buffer limit. T3c2b moves only
the compact norm/count reduction to an opt-in GPU kernel. The existing
`moe_combine` remains the sole writer of target output. The diagnostic kernel
writes per-block/per-lane summaries into a fixed, accounted decode-arena tensor;
`Runtime::decodeAsync` reads and serializes them after the GPU command completes,
so no per-block host event is added. The CPU helper remains the fixture oracle.

T3c2c resolves the observed 601-vs-512 preflight rejection: host-only graphs may
stream past the estimate because their host runner guarantees progress, while
graphs containing external signals or waits retain the queue-depth cap. Focused
Metal tests cover long awake/deferred chains and blocked mixed graphs. T3c3 is
complete: paired trace-off/on screens on two prompts have exact 128-token ID
parity, with five sampled blocks and 470 valid summaries. The evidence is local
to those prompts and blocks and is not extrapolated model-wide. Missing-route
contributions vary materially by block; this does not justify an unverified
cached-only approximation. No throughput claim comes from the forced
`--verify-rows all` screens. R2b maps to T3c1–T3c3 and T3c2b/c. Never run two
model instances concurrently.

## File and interface touchpoints

| File/module | Current behavior and planned change |
|---|---|
| Splash `runtime/metal/MetalBackend.hpp`, `MetalBackend.mm`, `runtime/model/Model.hpp`, `Runtime.cpp`, `DecodeTrace.hpp`, `runtime/engine/Status.cpp` | Decode host steps can keep GPU awake or be deferred. Preserve command-span validity, measure actual `host_step_wait` command-buffer duration separately, carry exposed host-gap timing into per-cycle decode traces and model-lifetime `/status`, and mark missing/nonmonotonic GPU timestamps invalid. No scheduling or shader changes. |
| Splash `runtime/model/ExpertStore.cpp`, `.hpp`, `ExpertPredictor.hpp/.cpp`, `ExpertStoreStats.hpp`, `ExpertServiceTiming.hpp`, `ExpertReadAhead.hpp` | Existing shared per-layout recycler and per-row predictor admission remain the fallback. Add a disabled-by-default call-level cold-score path that consumes exactly eight score rows, masks residency/in-flight/prior plan state, verifies checkpoint and serving-source identity, and nominates only bounded speculative reads. It bypasses per-row active compaction only for this explicit all-eight call-level policy; authoritative target routes remain unchanged. |
| Splash `runtime/model/SsdReaders.hpp`, `.cpp` | Shared priority/deadline queue and byte admission; preserve demand priority and all callers while adding bounded cancellation/readiness only if needed. |
| Splash `runtime/engine/Status.cpp`, `BatchTrace.hpp`, `runtime/model/DecodeTrace.hpp`, `runtime/ops/MoeTrace.hpp` | Publish validity-qualified counters/timeline identity and bounded trace records; preserve status compatibility and account for tracing overhead. |
| Splash `dev/tools/expert_predictor_join.rb`, `dev/tests/tools/expert_predictor_join_test.rb` | Existing join accepts only decode trace v1 and caps input/output at 512 MiB; extend it to validate schema-2 timing-validity flags and stream explicitly bounded inputs and joined output up to 2 GiB. |
| Splash `runtime/engine/RuntimeResources.mm`, `MemoryGovernor.cpp`, `runtime/model/ModelFactory.cpp` | Exact plan/growth admission and footprint lifecycle; keep guard and reject or safely handle staging-width mismatches. |
| Splash `runtime/model/Runtime.cpp`, `VerifyBudget.cpp`, `DFlashDraft.cpp`, `runtime/ops/DraftSelector.cpp` | Verified draft/target scheduling; preserve sampled pre-draw maximum-row and target-only behavior. |
| Splash `dev/tests/engine/` and `dev/native.mk` | Focused ownership, tracing, rollback, width and verification fixtures; include fail-first evidence for every coverage claim. |
| Kaplumba `spec/splash-iq3-sustained-42-47tps/tools/` and this spec's `tools/`, `evidence/` | Reuse trace validators and exact geometry; implement bounded, reproducible equal-byte replay and evidence reports where needed. |

No on-disk model format change is required. Any byte-exact sidecar remains
conditional on the parent's existing internal free-space gate and a spec
amendment defining manifest, checksums, crash recovery and physical-byte cost.
No model weights are copied into this repo.

## Dependencies, risks and fallbacks

- Attribution must preserve normal graph causality and establish trace
  completeness; if profiling changes scheduling, use it only for diagnosis
  and verify rates trace-off. A missing OS physical counter stays unknown.
- Short traces and a fitted per-layout table may overfit. Compare warm/cold
  held-out routes at equal bytes; if the potential is too small, do not ship
  that policy as the path to 42.
- The one-lane staging profile already funds the live baseline arena; compare
  equal arena sizes when isolating lane effects. Enforce width-one admission or
  prove wider requests safely use multiple staging rounds; reject mismatches.
- A larger expert arena competes with KV, state, staging and prompt restore.
  Require actual phase footprint and host swap evidence before growth; keep
  17.5/18 GiB limits and safe old-profile fallback on denial.
- Predictor misses consume SSD bandwidth and can delay demand. Bounded
  in-flight bytes, demand reservation and failure/lease tests are mandatory;
  retain the current safe path if the predicted pipeline loses or errors.
- The cold-score checkpoint was trained on max-over-eight router scores while
  the existing per-row predictor compacts rows using `verify_rows`. The new
  call-level path is valid only when exactly eight score rows are present and
  all score rows are causally prior to the demand block. Route-miss labels are
  active-demand only; all-eight score features are context. Any ambiguity or
  mismatch disables learned admission and preserves the existing policy.
- More draft rows may cost more expert reads and change sampled-width
  selection. Verify exactness and end-to-end rate, not acceptance alone.
- `SsdReaders` serves expert, KV, state and page-tier callers; preserve their
  correctness and shared-budget behavior when changing its scheduling.
- Only one model process at a time. Agents work in distinct worktrees and
  `CARGO_TARGET_DIR`s, with no concurrent edits to the same file; launch
  directly and treat engine exit 75 as busy.

## Requirement → task mapping

| Requirement | Tasks |
|---|---|
| R1 identity and attribution | T0, T1, T2a, T2b |
| R2 feasible cache and memory bounds | T3a, T3b, T4, T5 |
| R3 exact residency and read-ahead | T5, T6, T7, T8a, T8b, T9 |
| R4 verified tokens per pass | T2a, T10 |
| R5 sustained throughput and exactness | T9, T10, T11, T12 |
| R6 memory, correctness and lifecycle | T4, T6, T7, T8a, T8b, T11, T12 |
| R7 delivery and evidence | T0–T13 |

Update `tasks.md` immediately as each task is finished, record its source
commit and add noteworthy findings to `implementation_notes.md`. Use a
separate bookkeeping commit when a task's own commit hash cannot be included
in the commit it identifies. Do not mark the spec complete based on an
instrumented screen or a partial acceptance matrix.
