# 72 tasks — one per live test, in queue order. Mark [x] with verdict + session id when done.

Memory baseline: swap 3156 MiB, no model process. STOP at swap +2 GB or runner "KILLED (memory pressure critical)".

- [x] T01 P10 — KEEP. guard PASS every arm (2362 slots/4738 MiB). ABAB×5: ON median 8008.6 ms (spread 93.6),
      OFF median 13559.8 ms (spread 707.1) → −5551.1 ms post-Enter TTFT. answer md5 identical all 11 reps.
      Caveat: win is from typeahead generally, not proven from 2048-alignment (sabotage cached more/was faster).
      Memory stable (swap 3218→3178 MiB). Worktree wt-72-p10, no commit.
- [ ] T02 P12 — launching next.  T03–T16 — queued.
- [ ] T02 P12 — background prefill on attach. cached_tokens + Enter TTFT A/B.
- [ ] T03 P29 — fixed split-K. bitwise-across-M (M=1..1664) + speed ABAB.
- [ ] T04 D23 — I1 lend scratch. run69 tg4 ABAB≥3; footprint/swap proof.
- [ ] T05 D19 — SSD ceiling re-measure (offline, no model). rand2m median vs 6.875 GB/s gate.
- [ ] T06 D05 — unused lanes. rebuild width 2; slots/tok/s A/B.
- [ ] T07 D30 — PLE gather off path. ABAB tok/s + stage_ms; invalidation gate.
- [ ] T08 D06 — right-size scratch + lend. footprint ≤10.70 GB gate.
- [ ] T09 D20 — bundle VERIFIED small items. ABAB×2 + ident.
- [ ] T10 D07 — victim cache mincore census. KILL if overlap <300 MB.
- [ ] T11 D11 — resident proofreader probe. time 8-row forward; KILL if >25 ms.
- [ ] T12 P01 — layer-47 KV-only. ident harness + sabotage.
- [ ] T13 D04 — high-water instrumentation. 3-turn chat; KILL if slack <150 MB.
- [ ] T14 P06 — 256-token checkpoints. edit TTFT A/B + peak footprint.
- [ ] T15 D12 — layer-skip self-draft. τ + draft time; KILL if <1.3×.
- [ ] T16 P14 — thermal/powermetrics (expect sudo blocker). fallback pmset.
