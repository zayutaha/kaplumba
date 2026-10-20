# Exact scratch and KV memory optimization

Status: implementation in progress under user authorization; T1–T7 complete. Full-model acceptance remains pending.

## Goal

Reduce unnecessary scratch and FP16 KV allocations for Gxma-4-bit-split and its validated repacked counterpart on the 24 GiB M4 Pro, while retaining 16k context, bit-for-bit results, and existing prefill, decode, and TTFT performance. Target approximately 1 GiB of allocation savings through bounded decode scratch and removal of redundant sliding-prefill storage. Measure actual physical savings separately. This delivery consists only of specification, plan, tasks, and handover notes.

## Confirmed scope

The user selected scratch plus KV optimization, bit-for-bit equivalence, and specification files only. Their confirmation followed the proposed scope of retaining 16k context, protecting all speed metrics, and treating approximately 1 GiB as a target to validate rather than a promised result.

## Non-goals / restrictions

- No implementation, new tests, model runs, or checkpoint changes in this documentation task.
- No weight requantization, KV quantization, precision changes, approximation, context reduction, truncation of live history, altered sampling, or changes to model math.
- No promise of 15 GB or 15 GiB total residency. Packed layers and head alone account for approximately 16.05 GB / 14.95 GiB in the recorded census.
- Required scratch remains. No deleting live buffers or ignoring outstanding GPU accesses to make accounting smaller.
- No changing prefill chunk size to obtain savings: preserve the baseline work partition and arithmetic. No new O(L²) allocation, context-sized activation scratch, retained pool, or graph-shaped scratch.
- No weight offload/pinning changes, allocator-wide redesign, new on-disk cache format, Python code, or public API changes.
- Preserve tracked Metal hazards or prove equivalent explicit ordering; do not trade correctness for lower synchronization overhead.
- Preserve existing 3 bpw behavior and supported context limits, including its 32k policy. Preserve accepted 4 bpw overrides; default acceptance targets 16k.
- Do not weaken admission, force-load a run for acceptance, or claim closure of the outstanding coherence/memory spec.

## Requirements

1. **R1 — Reproducible baseline and complete accounting.** Freeze source commit plus any relevant working-tree diff, checkpoint identity/layout, route flags, chunk geometry, and hardware state. Census every scratch/KV allocation including `raw_b`, `raw_c`, queue-retained old buffers, and replacement overlap. Report owned allocation bytes, mapped bytes, and physical observations separately; count aliases only once.
2. **R2 — Bound decode scratch by use.** Derive auxiliary accumulator capacity from all supported consumer widths and split counts, including fallback and diagnostic routes. Do not multiply decode-only accumulator capacities by prefill rows. Reject insufficient capacity before dispatch. Keep the main accumulator large enough for prefill and the head.
3. **R3 — Size scratch to its live shape.** Audit remaining activation buffers and retained prefill scratch. Right-size single-row outputs to one row when every producer and consumer proves that bound; in particular, `last_hidden` receives only the final row before one-row final norm and vocabulary projection. Reuse or reclamation is allowed only where the full queued lifetime is disjoint, byte alignment is valid, arithmetic and scheduling remain equivalent, and speed gates pass. Never release storage while an encoded command still refers to it. Repeated chat turns must not acquire an allocation or synchronization penalty outside the performance gate.
4. **R4 — Exact sliding KV reduction.** Retain only the sliding history window per layer. Read older K/V from that ring and current-chunk K/V from existing scratch through a two-source accessor in the active attention kernel. Preserve baseline physical slot order, positions, causal/window masks, RoPE outputs, reduction grouping, and stored attention results. Do not append a whole chunk into a window-sized ring before its earliest queries finish. Do not merge separately normalized attention results. A design that changes a single required output bit fails. The current opt-in implementation is restricted to the scalar 256-dim, 2:1 GQA route and the one-token rollback used by current engine call sites.
5. **R5 — Full KV capacity and transitions.** Audit unused capacity and replacement peaks under the current 1.25x growth ladder. Reduce proven waste only if exact values, logical positions, rollback behavior, and speed are preserved. No eviction of live full-attention entries and no mandatory maximum-context preallocation. If no candidate passes, retain the existing policy and record the evidence.
6. **R6 — Lifecycle and admission.** Allocation plans and admission must match the chosen geometry and actual replacement order. Account for simultaneous old/new buffers and in-flight retention. Preserve reset, continuation, speculative verify/retract where supported, context-limit rejection, and failure atomicity. Reset returns caches to baseline; repeated grow/reset cycles must not produce retained-memory growth. Existing memory/headroom requirements remain in force.
7. **R7 — Bitwise equivalence.** Compare baseline and candidate on the same checkpoint/layout, inputs, seed, routes, and chunk boundaries. Require bitwise equality of logical live KV, attention outputs, layer taps, raw and softcapped logits, and greedy/sampled token streams. Layout changes may move bytes but cannot change logical values. No numerical tolerance or near-tie waiver applies. NaN/Inf is a failure. Different source/repacked baselines are each compared to themselves, not assumed mutually bitwise equivalent.
8. **R8 — Memory evidence.** Record allocation and physical-memory traces through load, prefill, decode, continuation, idle, and reset at short, 1k, 2k, 8k, and 16k total-context workloads. Use `/usr/bin/time -l` peak memory footprint with system pressure, unused memory, swap, and Metal census. Do not label `ru_maxrss` as footprint. Require zero added swap and no sustained paging attributable to the change. Approximately 1 GiB is a research target, not a mandatory number justified by weakening other requirements.
9. **R9 — Performance protection.** After correctness, run at least three interleaved A/B pairs per condition, with same-baseline A/A controls. Report median, min/max, MAD, and paired deltas for TTFT, prefill tok/s, decode tok/s, load/reset latency, and multi-turn continuation. No repeatable regression beyond measured control variability in TTFT, prefill, or decode is accepted. A noisy or inconclusive comparison does not establish neutrality; repeat under stable conditions or leave acceptance open. Include cache-growth and reset transitions, not just steady decode.
10. **R10 — Evidence and release discipline.** Every coverage claim requires recorded sabotage failure and restoration. Run one model process through `scripts/gpuq`, checking status before every run; exit 75 means busy. Keep small independently verified commits, tasks status, and contemporaneous implementation notes. No implementation begins until separately authorized.

## Acceptance criteria

- Accounting reconciles all allocated scratch/KV buffers, with a failing test when either auxiliary accumulator is deliberately omitted.
- Auxiliary decode allocations no longer scale with prefill row count; capacity boundaries and supported split-K/fallback routes pass bitwise and bounds checks with observed sabotage failures.
- The sliding design passes logical-KV and attention bitwise comparisons across wrap, chunk, window, masking, and continuation boundaries before full-model validation. If it fails exactness or speed, do not enable it or mark R4 achieved.
- At least five deterministic prompts spanning prose, arithmetic, Unicode, structured output, and multi-turn reference pass greedy and fixed-seed sampling checks, plus token-ID-controlled 1k/2k/8k/16k boundary workloads. Reserve generation space within each context limit; use at least 128 generated tokens for long-run comparisons.
- Five grow/reset/continuation cycles show correct outputs and no retained allocation staircase. Verify failure paths and queued-work ordering.
- Accepted changes reduce measured allocations, with the physical delta and uncertainty reported separately. Record individual and combined savings without double counting; target shortfall is disclosed and never compensated by approximation.
- R9 passes for the 4 bpw source and validated repacked production routes, with 3 bpw regression controls. Normal-load admission, no new swap, and existing headroom gates pass; otherwise full acceptance remains open.
- All implementation tasks have evidence, commit references, and closed or explicitly waived acceptance items. This documentation delivery itself makes no implementation or test-coverage claim.

## Open questions

- The public `retract_gpu_caches(tokens)` API accepts arbitrary rollback lengths. Current production call sites pass one token, which the bounded ring passes bit-for-bit. A synthetic two-token rollback after wrap loses an overwritten historical row. Before enabling the candidate by default, either constrain multi-token rollback for this path or add a bounded restoration design and test it.
- Full-model quality and speed, physical-footprint delta, and admission/lifecycle acceptance remain pending under T10/T11.
