# 72 tasks — one per live test, in queue order. Mark [x] with verdict + session id when done.

Memory baseline: swap 3156 MiB, no model process. STOP at swap +2 GB or runner "KILLED (memory pressure critical)".

- [ ] T01 P10 — HALTED BY MEMORY STOP-RULE. One smoke rep: 2048-aligned typeahead cached 3520/4311 tokens,
      answer md5 IDENTICAL to OFF (positive signal), but TTFT harness bug made timing invalid and ABAB≥5 never ran.
      Swap +2.54 GiB (>2 GB cap) → halt. Worktree wt-72-p10, no commit. See implementation_notes.
- [ ] T02–T16 — queued, NOT started (queue halted at T01 per user directive).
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
