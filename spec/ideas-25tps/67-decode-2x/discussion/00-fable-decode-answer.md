# Fable decode answer 1 (2026-11-18; prompt spec/prefill-800-implementation/fable-decode-1.md), condensed
- **Baseline:** 15.24 tok/s sampled; cycle 123.41 ms; yield 1.881 emitted tokens/cycle (60-decode-speed-freebuff/ideas.md:16-45).
- **Critical-path ledger (ms/cycle):**

  | Item | ms/cycle |
  |---|---|
  | Demand expert wait | 65.80 |
  | GPU outside host windows (incl. drafter 5.5-7) | 41.03 |
  | Host staging/planning | 10.78 |
  | Pickup+signal | 3.48 |
  | End→next submit | 2.29 |

- **Bytes:** demand reads 179.12 MB/cycle = 95.2 MB per emitted token (~45 whole-expert equivalents per token).
- **Floors (DERIVED):**
  - demand at 4.53 GB/s → 97 ms/cycle (19.4 tok/s);
  - at 7.71 GB/s → 80.8 ms (23.3);
  - all I/O+host hidden behind GPU → 41 ms (45.9; not achievable, because layer dependencies get in the way);
  - zero host cost → 17.6 tok/s.
- **More demand bandwidth was already tried** (ideas.md:225): demand busy rate 2.96→3.30 GB/s, but it displaced read-ahead;
  demand bytes 239→287 MB, and wait went 80.5→85.6 ms.
- **Fable's 3 small ideas:**
  1. Longest-piece-first within a demand batch (ExpertStore.cpp:1728, SsdReaders.cpp:599): ~0.86 ms expected.
  2. Drafter writes attention output in the projection's order, dropping the proposalQkv reorder (DFlashDraft.cpp:290):
     ~0.42 ms.
  3. Don't copy now.groups→again.groups for deferred retries (ExpertStore.cpp:2105,2157): ~0.27 ms.
  - All three: ~15.4-15.7 tok/s.
- **For 25 tok/s:** 2.99 emitted/cycle at 119.6 ms, OR -44 ms more at today's yield. The earlier wider verify gave +6%
  tokens/cycle for +19% time.
- **Fable's verdict:** the evidence does not yet support a path to 25.
