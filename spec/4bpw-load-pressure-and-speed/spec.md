# Gxma 4-bit loading pressure, decode, and prefill

Status: implementation authorized by the user on 2026-10-22. T1, T2 and T3a–T3b
are complete. The user explicitly authorized a forced full-model lifecycle trial
despite low host-reported free memory. Task states and commit hashes are tracked
in `tasks.md`.

Related documents: [technical plan](plan.md), [future tasks](tasks.md),
[research and evidence](implementation_notes.md).

## Goal

Explain and reduce the memory pressure caused by loading the existing Gxma
4-bit model on the 24 GiB M4 Pro, with the user's ordinary desktop applications
open, then improve ordinary decode and prefill using measured, bitwise exact
changes. Qualify conversations up to **20,000 total tokens**, including replies.
Keep actual hot-weight locking and always attempt interactive loading regardless
of host-reported memory availability; use OS memory observations as warnings
and evidence, not as a load gate.
Distinguish new swapping, compression, temporary loading peaks, and the minimum
resident working set; disclose any configuration that cannot physically meet
the green-pressure target under these constraints.

## Confirmed scope

The user confirmed the following after the AGENTS.md clarification interview:

- The affected model is Gxma 4-bit; the observed symptom is Activity Monitor
  turning yellow. New swap growth was not independently established by that
  observation.
- Memory pressure/swapping takes priority, followed by the best demonstrated
  decode and prefill gains. There is no newly promised absolute tok/s target.
- The supported test boundary is 20,000 total conversation tokens. Ordinary
  desktop use is the acceptance workload; a quiet-machine control is separate.
- Retain real locks for hot weights. Always attempt interactive CLI and server
  chat loading regardless of OS-reported memory availability or admission
  estimate. Keep warning and memory diagnostics; do not refuse based on them.
- Preserve bit-for-bit logits and same-seed output. Ordinary autoregressive
  decoding only; no speculation or KV quantization.
- The initially requested deliverable was the four spec documents only. The
  user later explicitly authorized implementation; follow the ordered tasks
  below, committing each independently.

The installed primary diagnostic checkpoint is
`~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`: EXL3 K4/MCG
column-major layers and a K8 vocabulary head. Qualification must freeze its
manifest and binary identity. A different 4-bit layout needs its own census;
the name “4-bit” alone does not establish identical loading behavior.

## Non-goals and restrictions

- Implement only the ordered, individually committed changes in `tasks.md`;
  retain every quality, memory, lifecycle, and measurement restriction below.
- Do not substitute the 3-bit checkpoint, requantize weights, change the
  vocabulary, prune computation, or introduce another model.
- Do not remove hot layer/head locks, silently accept partial locking as a
  successful memory fix, copy the packed model into an anonymous/private
  duplicate, or raise OS wire limits to conceal a shortage.
- Do not replace warning-and-continue chat with a refusal, approval prompt,
  hidden smaller context, or automatic application termination.
- Keep FP16 KV and existing arithmetic/rounding boundaries. No relaxed math,
  changed compiler math contract, tolerance-based output acceptance, or
  distribution-only substitution for the requested exact output.
- Keep online-softmax attention, bounded explicitly owned scratch, one model
  process, and the engine-owned GPU lock. No O(L²) score buffers, retained
  transient pool, context-sized activation scratch, or new Python code.
- No persistent checkpoint/KV format change is proposed. Keep complete
  checkpoint verification and existing corruption detection.
- The 20k acceptance boundary does not authorize silently changing the current
  32k default or claiming 32k qualification.
- Do not count already implemented shared mappings, bounded tensor views,
  sparse embeddings, or bounded sliding history as new improvements.

## Evidence and feasibility

See [implementation_notes.md](implementation_notes.md) and the raw `evidence/`
records for commands, identities, sampling limitations, and source citations.

The 2026-10-22 load-and-exit diagnostic reproduced OS warning pressure with no
conversation prefill: sampled system wired memory reached **18.55 GiB** and the
compressor increased by **1.63 GiB**. Requested unique weight locks were
16,059,351,040 B; 173,457,408 B remained evictable after `mlock` returned
`EAGAIN`. No new `Swapouts` or `vm.swapusage` growth occurred in this run.
This establishes loading pressure and partial pinning, not a fresh-swap claim.

The checkpoint's packed weights alone contain 16,052,649,984 B (14.95 GiB).
The current loader maps those weights shared and copies only 18,503,396 B into
its arena; it reported zero alignment copies and excludes the 2.82 GB embedding
view from GPU residency. A second full model allocation is not evidenced here.

The current geometry at 20k budgets 2,478,265,600 B of KV and up to 476,401,432 B
of forward scratch. Adding unique hot file pages, the small arena, KV, and
scratch gives approximately **17.73 GiB before other model/driver overhead**.
This is an allocation/working-set estimate, not a measured 20k peak. It leaves
approximately 6.27 GiB for macOS, other applications, compression, and remaining
overhead. It cannot guarantee green pressure under arbitrary desktop demand.

Consequently, fixing an accounting bug or shaving a small scratch allocation
cannot alone prove that this workload fits. A measured physical deficit must
remain explicit; loading successfully is not the memory acceptance criterion.
The user initially authorized T3c to bypass the host-memory admission estimate,
then clarified that interactive chat should always force the load. OS memory
estimates and failed counter collection are diagnostic only and do not gate the
attempt. This does not claim that the workload meets the green-pressure or
no-new-swap acceptance target.

## Requirements

1. **R1 — Explain the complete loading demand.** Inventory unique physical hot
   pages, cold mappings, arena/sign/norm copies, Metal resources, CPU metadata,
   verification buffers, pipeline initialization, warmup, initial KV, and scratch.
   Locate the phase of each pressure/locking failure. Separate confirmed
   mechanisms from hypotheses and transient peaks from steady demand.
2. **R2 — Use valid memory instruments.** Capture idle-before, load, ready,
   prefill, decode, reset, unload, and idle-after. Record OS pressure, wired and
   compressor pages, cumulative swap-out deltas, current swap usage, OS process
   accounting, unique locked pages, and allocations. Neither `ru_maxrss`,
   charged `phys_footprint`, Metal allocation size, nor arena size alone is a
   complete physical-memory budget. Never add overlapping counters/aliases.
3. **R3 — Preserve loading and locking semantics.** Always attempt interactive
   CLI and server loading regardless of OS memory estimates, with a clear
   warning; retain successful locks through model lifetime, and report
   requested/locked/failed/evictable bytes accurately. A failed lock must
   remain visible. Memory qualification requires the entire selected hot set
   actually locked; warning-and-continue behavior must still work on shortage.
4. **R4 — Reduce evidenced overhead first.** Measure verification cache effects,
   cold resource exposure, temporary initialization lifetimes, and scratch
   liveness. Retain a memory change only after its saved bytes and peak effect
   are demonstrated through the real loader/forward path without numerical or
   sustained-speed regressions. Do not claim an unlocked model as the fix.
5. **R5 — Qualify 20k growth and lifecycle.** Exercise 1k, 2k, 8k, 16k, and 20k,
   cache growth boundaries, window/chunk boundaries, reset, repeated turns,
   cancellation/EOS, output failure, unload/reload, and lock/allocation failure.
   Preserve complete conversation semantics and release ownership correctly.
6. **R6 — Improve the actual decode route.** Attribute unprofiled ordinary chat
   decode before selecting experiments. Verify sparse-row staging, deferred
   submission, effective command-buffer limits, K4 layer and K8 head routing.
   T10's opt-in coarse timeline must observe existing command-buffer completions
   without adding boundaries, waits, or disabling deferred sparse submission.
   Rank submission changes and existing exact QKV/transform candidates before
   another unbounded kernel search. Record speed with and without long history.
7. **R7 — Improve actual prefill and TTFT.** Benchmark short rendered chat turns
   separately from long cold prompts. Verify which command-buffer setting each
   caller consumes. Qualify existing small-query/SIMD-row K4 candidates first;
   then use measured long-query GEMM/attention shares to choose bounded work.
   Measure full first-visible TTFT as well as pp/s, with no prefix reuse in the
   cold-prompt benchmark.
8. **R8 — Prove exactness and test reachability.** For each future candidate,
   compare actual selected PSOs, raw FP32/materialized FP16 boundaries, every
   sampler-input logit row, all generated IDs, and same-seed sampled output.
   Exercise real checkpoint shapes/offsets/tails and the production entry point.
   Deliberately corrupt the actual candidate and its routing and observe a
   diagnosable failure before claiming test coverage; restore and rerun.
9. **R9 — Require repeatable net gains.** Freeze source, binary, checkpoint,
   environment, context, and actual token counts. Use interleaved A/B with A/A
   controls, repeated sessions, medians/spread and paired uncertainty. Retain a
   speed change only when the application gain exceeds measured A/A noise and
   its paired confidence interval excludes zero, without a material regression
   in another required metric. Profiled rates and isolated projection gains
   cannot replace application measurements.
10. **R10 — Make the physical-fit decision explicit.** Publish the measured
    desktop envelope and remaining byte deficit/headroom. If the exact 4-bit
    hot set plus required KV/scratch and ordinary desktop demand cannot fit,
    record an unmet memory target with the quantified reason. Do not declare
    success by rejecting the load, closing apps, reducing context/quality,
    removing locks, or treating an optimistic estimate as a measurement.

## Acceptance criteria

The specification/research delivery is complete. Product implementation is now
authorized and is complete only under the criteria below.

For future implementation:

- **AC1 — Memory behavior:** in the frozen ordinary-desktop workload, cold and
  warm loading, prefill/decode through 20k, reset and unload/reload stay at normal
  OS pressure with no new swap-outs or swap-used increase during valid trials.
  Confirm Activity Monitor's graph alongside the OS trace. Pre-existing swap
  need not become zero. Background-contaminated trials are rerun, not passed.
- **AC2 — Real residency:** all 16,059,351,040 selected unique hot-page bytes for
  this checkpoint are locked, no hot copy is introduced, cold embedding/vision
  ranges remain outside bulk GPU residency, and failure still warns/continues.
  Keep independent OS observations and the loader ledger; one cannot replace
  the other. Page-boundary overlaps must be counted explicitly.
- **AC3 — Honest accounting:** byte accounting includes mapped hot weights,
  deduplicates aliases, explains the observed peak, and reports uncertainty in
  host supply instead of claiming all inactive memory is free. No guessed
  `task_vm_info` ABI or new per-token telemetry is introduced.
- **AC4 — Exact speed benefit:** retained decode and prefill changes pass R8–R9
  on their targeted workloads, preserve other metrics within measured noise,
  and include first/subsequent turns, greedy and sampled cases, and long-history
  behavior. No absolute throughput is promised before it is demonstrated.
- **AC5 — Lifecycle and evidence:** failure/rollback tests, deliberate mutation
  failures, raw measurements, commands, and per-task commits are recorded.
  All future tasks are either implemented and verified or explicitly rejected
  with evidence; an infeasible memory verdict leaves AC1 unmet.

Forced interactive loading is intentional in this spec. The force bit alone
does not invalidate a future trial; failed locks, warning pressure, swap
activity, insufficient physical headroom, or invalid instrumentation do. This
updates the admission-only qualification assumption for this workstream and
does not claim completion of older performance specs.

## Open questions

None about user scope. Achievable memory savings, the desktop fit envelope,
cold-verification peak, and exact end-to-end speed gains are explicit future
investigation outputs, not assumed results.

## Measured status (T9, 2026-10-22)

The first complete current-candidate and frozen-baseline 20k desktop runs are
preserved in `evidence/t9/`. Both forced matrices completed through reset and
reload, but both caused new system swap-outs and reached 6% reported free-memory
pressure. The candidate's first load also left 57,819,136 B of selected hot
pages evictable. AC1 is unmet; candidate AC2 is unmet. The candidate reduced
measured model allocations by 111,411,200 B, but that does not establish 20k
memory fit or a throughput gain. See the evidence summary for exact commands,
timings and OS measurements.

## Final implementation verdict (2026-10-23)

T1–T18 are complete as implementation, measurement, or evidence-backed
no-promotion decisions. Forced interactive loading remains the chosen behavior:
the host estimate warns, but does not gate the load. T16 verified one
19,872-token prefill plus one decode forward can complete with all
16,059,351,040 eligible hot-weight bytes pinned. T9 remains the ordinary-desktop
acceptance matrix and failed AC1: it observed new swap-outs of 73,924,608 B
(candidate) and 101,318,656 B (baseline), 6% pressure, and a requested 20k peak
293,856,316 B above physical memory before reserve. AC2 is inconsistent across
runs: the T9 candidate's first load left 57,819,136 B unlocked, while the T9
baseline and T16 profile run locked all eligible bytes. AC3's hot-backing,
alias, and host-supply accounting is implemented; a reliable Metal-inclusive
process footprint peak remains unmeasured. AC4 is unmet: no speed candidate is
promoted. T15 Direct-A measured an exact 8.50% long-prefill gain but left
57,819,136 B unlocked; exact decode candidates were below noise, and other
attention alternatives violated bit identity or lost throughput. AC5's
mutation evidence, commands, and task commits are recorded. This is not a claim
that the original swap or speed problem is fixed.

## Follow-up continuation (2026-10-23)

The user reopened this workstream and authorized continued implementation
after the T18 no-promotion verdict. T1–T18 remain completed history; follow-up
tasks in `tasks.md` must meet the same exactness, full hot-weight locking,
20,000-token, and ordinary-desktop constraints. The user's instruction to
force loading means host estimates never reject interactive chat; it does not
waive the no-new-swap criterion or make a partially locked speed run valid.

The follow-up first establishes whether app-owned memory can be lowered without
changing the 20k token budget, FP16 KV, hot-weight locks, or bounded
online-softmax design. If remaining physical pressure comes from OS/desktop
demand or irreducible model state, report that constraint precisely rather
than claiming a swap fix. Independently, requalify the existing exact Direct-A
long-prefill route under complete hot locks and actual chat/TTFT timing before
considering a production default. No approximate arithmetic is authorized.

The installed 4-bpw default context ceiling is 32,768 tokens. A 20,000-token
acceptance run must explicitly set `KAPLUMBA_CONTEXT_LIMIT=20000` before
loading; this keeps the existing default intact while making the requested
capacity visible to admission and KV growth. Compare that configuration with
the 32,768 default to determine whether the earlier 20k matrix paid for a
larger KV capacity than the stated workload. This only affects KV after
prefill/growth and cannot be presented as a fix for startup pressure caused by
the locked weights and desktop workload.
