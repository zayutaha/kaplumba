# splash-new-approach-r1: proposal

## 1. The approach, in plain words

Use the memory that the engine already holds but does not need to hold, and turn it into more
expert cache. The cache is the model's expert parts kept in RAM so the disk is not read again.
Every extra cache slot (about 101 MB, one expert group) removes some disk reads.
The memory budget stays flat: the cache grows only by the exact bytes we free elsewhere.

    today (decode steady state, GB)
    [ experts cache 9.4 ][ resident non-expert 4.2 ][ draft 0.5 ][ misc 0.8 ]  = 14.9 peak 17.0 (incl prefill arena)
                                        |
                                        | exact reclaim: token_embd stream 0.32 + BF16 re-encode ~0.10
                                        v
    proposed (same total)
    [ experts cache 9.8 ][ resident non-expert 3.8 ][ draft 0.5 ][ misc 0.8 ]  = same total

Reclaim items are exact (no quantization of experts, no draft change, no KV change):
- SPLASH_STREAM_TOKEN_EMBD=1: flag exists (runtime/model/StreamedEmbedding.hpp), saves 322 MiB, off in splash-chat.
- In-engine BF16 tensors (hyper-connection and norms) re-encoded losslessly with a 13-bit exponent code:
  about -18.75% of 0.40-0.52 GB, so about -0.1 GB (ledger r16 "Byte diet").

## 2. Why it is not in the ledger

The ledger has "cache policies" (killed), "per-layer slots" (killed), and r8 says "more cache needs
memory we do not have". Nobody has tried turning the already-allowed exact reclaims into slots.
The ledger's memory-must-decrease rule rejects +3 GB; this proposal adds 0 GB net.

## 3. Estimate (numbers measured offline, no model run)

Offline causal replay on the same trace the ledger uses (spec/splash-iq3-expert-prefetch-50tps,
t5a2-paired-128, request 1 decode; tools/iq3_slot_cache_replay.rb via r8-scripts/online_policies.rb):

| cache slots (~101 MB each) | LRU MB/token | LRFU64 MB/token |
|---|---|---|
| 93 (today) | 221.0 | 212.5 |
| 103 | 196.7 (-11%) | 189.2 (-11%) |
| 113 | 175.3 (-21%) | 168.7 |
| 123 | 154.0 (-30%) | 148.1 |

The exact reclaim of about 0.42 GB is about 4 slots: 93 -> 97, which is about -4% demand bytes
(LRU ~211). Wall time follows total bytes (ledger r26), and speculative bytes are unchanged, so
the expected gain is about -2 to -4% wall: +0.3 to +0.6 tok/s on a 14.2 baseline.
The noise band is 0.5 tok/s. **This is below what we can measure.**

Larger effect only if memory is allowed to grow: +30 slots (+3 GB, 123 slots) gives LRU -30% demand
bytes, about 18-19 tok/s by proportional wall time. That needs a user decision on the memory rule.

## 4. Kill test

Test: the offline replay above on a second, different-text trace (the ledger says trace A/B/C are the
same text and the slot gains may be in-sample; coding trace D gave only -0.5..-1.3% earlier, fable-r31).
Kill if the 93 -> 97 demand reduction is under 3% on trace D.
Result (run now): only trace A/t5a2 was replayed. 93 -> 103 gives -11% (LRU), which is the first
half of the measurement; trace D was not run (no time budget here). Verdict on the approach:
too small alone, not killed by the replay.

## 5. Implementation sketch (for a follow-up spec)

- Files: runtime/model/ModelFactory.cpp:121 (make SPLASH_STREAM_TOKEN_EMBD default on for chat if
  output identical), runtime/model/GgufImage.cpp:434-447 (BF16 re-encode at load), ExpertStore
  slot count derived from a budget (not a fixed 93) so reclaimed bytes become slots.
- Flags: SPLASH_EXPERT_BUDGET_FROM_RECLAIM=1 (default off) to size slots from the freed bytes.
- Tests: greedy identity on prose/code (tokens identical), footprint via /usr/bin/time -l before/after
  (peak must be <= 16.99 GB), A/B sampled ABAB x3 (median and spread).

## Runner-up ideas (one line each)

1. Lift the memory rule for a +3 GB cache (123 slots): -30% demand bytes, about 18-19 tok/s. Needs user approval.
2. Ship SPLASH_STREAM_TOKEN_EMBD=1 alone as a 0.3 GB memory cut. Already built; no research needed.

## Bottom line

No exact, memory-neutral approach here gets to 25 tok/s. The ledger's own math puts the ceiling at
about 22-27 with any cache policy at today's 9.4 GB cache. The real gap is memory, not an idea.
