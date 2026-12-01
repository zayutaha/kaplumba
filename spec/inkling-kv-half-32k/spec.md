# inkling-kv-half-32k

## Goal
Halve the RAM taken by Inkling 2 Mini's KV cache while a single chat is actively generating at a 32k-token context, with no quality loss and no speed loss. Baseline to beat (prior measurement, re-measure in T1): ~1,584 MiB active KV at 32k decode (spec/inkling-active-kv-lossless/evidence/decode-samples.json). Target: <= 50% of the T1 baseline, i.e. ~792 MiB.

## Interview answers (user, 2026-12-01)
- Model: `inkling-2-mini` (Splash engine, `--kv-format bf16`, `--max-context 65536`, Studio port 9321).
- Metric: active KV RAM at 32k while generating (only this point is the pass/fail gate). Idle-between-turns, 64k, faster follow-ups and longer chats are welcome side effects, measured but not gated.
- SSD reads and writes during a chat: allowed, if speed is unchanged.
- Lossless (bit-exact) compression: allowed. Quantization / rounding: forbidden.
- Branching back to an older message must NOT get slower.
- Coordinator may stop and restart Studio for measurements.
- Workers: agy (default per AGENTS.md §6.2). Two jobs in parallel: A builds the parked disk-copy idea; B researches further savings.

## Non-goals / restrictions
- No KV quantization, no weight changes, no lowered precision, no shortened sliding window, no reduced max context, no eviction of history attention needs.
- Greedy output token IDs identical to baseline; logits bitwise identical where the path is deterministic.
- No regression beyond interleaved run-to-run spread in: decode tok/s at 32k, TTFT of a follow-up, cold prefill tok/s, time to branch back to an older checkpoint.
- No new hardware (AGENTS.md §8). No shifting the cost to expert cache, weights or another process. Memory moved from KV into some other RAM bucket does not count as saved.
- One model process at a time; workers never load the model except via `gpujob.py`, and in this spec the coordinator owns all model runs.
- Workers do not commit; coordinator commits.

## Requirements
R1. Baseline at 32k decode: active KV allocated bytes (engine `/status` kv snapshot) and process phys_footprint (`/usr/bin/time -l` or `footprint`), 5 interleaved runs, medians + spread. Same launch args as Studio except as noted.
R2. Byte budget: split the 32k active KV into global-layer K/V, local (sliding-window) K/V inside the live window, local K/V of already-passed full pages, allocator/extent slack, second-lane reservation, and anything else. Every byte attributed from source + live counters, not assumed.
R3. Feasibility gate: from R2 state which exact mechanisms can return >= 50%, with a per-mechanism byte ceiling and a speed-cost estimate grounded in a measurement (e.g. fraction of decode time spent reading global KV at 32k). If no combination reaches 50% under the restrictions, say so with numbers and report the best reachable figure.
R4. Candidate A (parked idea): free the local-layer K/V of already-passed full pages that have an exact full disk copy (spec/inkling-active-kv-lossless T5/T6, patch now committed as 85f6ee2 on branch kvhalf-a). Make it production quality: no stray logging, works with Studio's launch (or document why lanes=1 is required and measure that), branch-back restore from the disk copy proven exact and not slower than baseline.
R5. Candidate B+: whatever R3 ranks highest beyond A (examples to evaluate, not presumed: lossless compression of cold global pages decoded inside the attention kernel; SSD residency of global pages with prefetch that hides under compute; removing second-lane / slack reservation; deduplicating copies). Build only after R3 shows it is needed and plausible.
R6. Every kept change: matched A/B at 32k (5 interleaved pairs) showing active KV and phys_footprint reductions, identical greedy tokens on >= 3 prompts incl. a branch back, and no speed regression per restrictions.

## Acceptance criteria
- Active KV at 32k decode <= 50% of the T1 median, measured on the engine (not a standalone probe), with matched phys_footprint drop of the same order.
- Token identity, speed gates and branch-back gate pass.
- All unit tests added with a sabotage check recorded (AGENTS.md §3 coverage rule).
- If 50% is infeasible: a written, numeric proof in implementation_notes.md and the best kept result, reported to the user; target not silently lowered.

## Feasibility verdict (T3, 2026-12-01)
50% active KV at 32k is not reachable with bit-exact output and no speed loss: global-layer K/V is 1,021 of 1,314 MiB and is read in full every decode token. Proof and numbers: research.md §R3. User decision 2026-12-01: "Take the lossless win" — build and measure the no-loss changes (Candidate A: disk-backed passed full pages, 2-lane-safe; Candidate B: finer KV extents + empty-runway trim). Acceptance becomes: measured active-KV and footprint reduction at 32k (cold) and multi-turn 32k, with all exactness/speed gates unchanged. The 50% figure is recorded as infeasible, not lowered silently.

## Scope extension (user, 2026-12-01: "we need it more reduced ... keep deploying agy")
R7. Cheap exact codec for global-layer K/V read inside the decode attention kernel (job D). Bit-exact BF16 round trip; candidate scheme: per-tile exponent base + small exponent offsets with raw escape, mantissa/sign raw. Gate: GPU microbenchmark on real model-produced pages (spec/inkling-active-kv-lossless/evidence + tile_probe.mm) must show the packed attention read no slower than raw (interleaved, medians) before any engine integration. Report bytes saved incl. directories/escapes.
R8. Idle-between-turns KV RAM (job E, research first): the ~2.1-2.3 GB idle KV allocation (pages_cache ~1,022) — design an exact way to return at least half of it (e.g. cached pages of chats other than the most recent one keep only their exact disk copy) with no slower follow-up TTFT in the current chat and no slower branch-back in the current chat. Measured, not projected.

## Open questions
- Q1: Does Studio need two lanes? The patch requires lanes=1. (Prior answer in spec/inkling-32k-footprint: two-chat server may be turned off for experiments; product use needs confirming.)
- Q2: Fraction of decode time spent in global attention at 32k (decides whether a slower compressed read is invisible).
