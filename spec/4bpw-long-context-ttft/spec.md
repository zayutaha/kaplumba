# 4 bpw long-context decode stability and TTFT

## Goal

For the verified Gxma 4 bpw split-repacked checkpoint on the M4 Pro, preserve
the short-context decode rate at 16k and 32k context without swapping-induced
collapse, while bringing first visible output for a typical short interactive
turn (15–30 newly entered tokens) to at most 300 ms. Keep exact model outputs,
the existing EXL3 weights and FP16 KV representation, and the current short-
context 15.8 tok/s acceptance target. Measure full-prompt TTFT separately from
short-turn TTFT; a 16k or 32k cold prefill is not subject to the 300 ms target.

## Non-goals and restrictions

- No KV quantization, weight requantization, reduced precision, approximate
  arithmetic, skipped layers, speculative decoding, or output-quality loss.
- No O(L²) score matrix, context-sized scratch pool, extra full-model weight
  copy, or new on-disk weight format.
- Preserve 3 bpw behavior and all current memory-admission, pinning, cache
  ownership, and reset safeguards unless a measured blocker is amended here.
- No performance claim from forced-load runs; forced runs are diagnostic only.
- Single model process at a time, through `scripts/gpuq try --`, with current
  telemetry and A/A controls.

## Requirements

1. **Reproducible baseline.** Record verified checkpoint identity, source tree
   and binary identity, prompt token counts, sampling settings, TTFT, prefill
   rate, decode rate, context, physical footprint, and system/process swap for
   31/200 short decode and 16k/32k long-context cases.
2. **TTFT accounting.** Define TTFT from completed user submission to first
   visible non-empty output. Report tokenization/render, prefill, first-token
   selection, detokenization, and output/flush costs separately. For 15–30 new
   tokens with a warm resident model and KV history, median TTFT must be ≤300 ms
   over at least 10 runs, and no run may exceed 350 ms. Model load is excluded.
3. **No context-related decode drop.** At both 16k and 32k, the median rate for
   generated tokens 33–200 must be statistically indistinguishable from the
   short-context 33–200 rate under interleaved A/A controls. Report all samples,
   median, range, MAD, and A/A spread. In addition, the long-context median may
   not be below the short-context median by more than 2%; no sample may collapse
   below 90% of the short-context median.
4. **Existing short target remains.** The verified 4 bpw checkpoint must still
   meet the parent spec's 15.8 tok/s short-context median on its fixed 31/200
   greedy benchmark.
5. **Exactness.** Baseline and candidate must produce identical token IDs and
   identical compared raw/final logits for greedy and the default sampler at
   short, 16k, and 32k contexts. Any arithmetic or route change must have a
   fail-first test at the actual production entry point.
6. **No paging collapse.** The normal-admission 16k/32k runs must capture
   `/usr/bin/time -l` physical footprint, `vm.swapusage`, process swap, memory
   pressure, and page-in deltas. A run with new process swap or a decode rate
   below the limit in R3 fails acceptance even if its median passes.
7. **TTFT/decode decomposition.** Establish whether long-context loss is caused
   by memory pressure, KV attention, cache growth/copy, command submission, or
   sampler/streaming overhead before selecting a production change.

## Acceptance criteria

- 15–30 token warm-history chat: median TTFT ≤300 ms over 10 runs, max ≤350 ms.
- 16k and 32k: normal-admission decode rates satisfy R3, with ≥10 interleaved
  runs per context and a stable short-context control.
- Short 31/200 greedy decode median ≥15.8 tok/s.
- Exact output and logit criteria in R5 pass; no new swap or failed admission.
- Focused and regression tests pass, with every changed branch sabotage-tested.
- `tasks.md` and `implementation_notes.md` contain per-task results and commits.

## Open questions

The user confirmed the 16k and 32k comparison contexts and the 300 ms
short-turn TTFT target. Cold long-prompt TTFT is reported independently because
the 300 ms target applies to typical short turns with resident history.

The verified model's minimum weight-plus-KV traffic puts the 32k upper bound at
13.95 tok/s on 273 GB/s rated bandwidth, before auxiliary traffic or compute.
R3 combined with R4 requires at least 15.484 tok/s. Which threshold should be
revised if implementation reaches the measured hardware limit: the 15.8 short
target, or the ≤2% long-context drop? Until this is resolved, these criteria
cannot jointly be declared complete.
