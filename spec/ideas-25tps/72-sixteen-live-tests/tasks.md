# 72 tasks — one per live test, in queue order. Mark [x] with verdict + session id when done.

Memory baseline: swap 3156 MiB, no model process. STOP at swap +2 GB or runner "KILLED (memory pressure critical)".

- [x] T01 P10 — KEEP. guard PASS every arm (2362 slots/4738 MiB). ABAB×5: ON median 8008.6 ms (spread 93.6),
      OFF median 13559.8 ms (spread 707.1) → −5551.1 ms post-Enter TTFT. answer md5 identical all 11 reps.
      Caveat: win is from typeahead generally, not proven from 2048-alignment (sabotage cached more/was faster).
      Memory stable (swap 3218→3178 MiB). Worktree wt-72-p10, no commit.
- [x] T02 P12 — KILL. Guard PASS. Text-file analog (image attach impossible: language-only model): cached 0→~4496,
      TTFT −10.3 s (>>spread) BUT 1/4 greedy pairs changed the answer (int8 KV-cache reuse, engine-level — not fixable
      by client wiring). Violates EXACT. Worktree wt-72-p12, uncommitted.
- [x] HF MoE-streaming blog research — NEUTRAL: slot pool/LRU/next-layer prefetch/3-bit/early-commit all already ours
      or already tested; new bits are PyTorch-MPS artifacts. No GPU run warranted. No file changed.
- [x] T03 P29 — KILL by strict rule (gain inside group spread) BUT mechanism correct: bitwise 6/6 across M,
      sabotage breaks, 1.7–3.7× kernel speedup, paired delta ~−0.12 to −0.14 s matches −0.173 s derivation.
      RETRY QUEUED (user: promising failure → variant): paired-only ABAB×10, quiet-box, long paste. wt-72-p29.
- [x] T04 D23 (I1) — KILL. Guard PASS all arms. ABAB×3: +0.39 tok/s (inside spread, one negative pair);
      cache grow→shrinks each turn (benefit never sustains); peak +1.8 GB beyond approved waiver. Swap growth ZERO,
      fixed-prompt identity PASS — but speed gate failed. Stays flag-gated. wt-72-d23.
- [x] T03b P29 RETRY — KEEP. Guard PASS 20/20. Paired Δ paste5k −123 ms, 9/10 favour NEW, sign test p=0.0215<0.05;
      paste8k −112 ms, 8/10, p=0.109 (directional). Bitwise 6/6 + sabotage breaks. Answer md5 identical 40/40.
      Memory flat (swap 1650 MiB zero growth). CANDIDATE TO IMPLEMENT. wt-72-p29.
- [x] T05 D19 — KILL. Offline (no model). Disk 39 GiB free. rand2m medians 6.47(8thr)/6.70(16thr)/6.69(C sweeper)
      → across-method ~6.69 GB/s, BELOW 6.875 gate (~3%). Resolves 4.8 vs 6.94 conflict to ~6.7 today. Bucket C dead.
      Final (clean measurement, not promising). No files changed.
- [x] T06 D05 — KILL (final, not promising). Guard PASS. Premise STALE: engine already defaults to 1 decode lane at
      runtime (RuntimeArenas.hpp:42 decodeLaneCount→1); arena FIXED 4950M/2362 slots for 1,2,4 lanes — zero reclaim.
      2 lanes −0.205 tok/s vs 1 (inside spread). Width-2 edit fails 9 static_asserts (ABI refactor, still no arena gain).
      No retry. wt-72-d05.
- [x] T07 D30 — KILL (final, not promising). Guard PASS 20/20. Prefetch mechanically works (hit +5pp, stage mean
      −9.3%, decode reads −10%, exactness PASS greedy 4/4, memory ZERO swap growth) but tok/s A 9.095 vs B 9.055,
      paired −0.11 spread 0.80 (one negative pair), stage p50 unchanged — host stage not bottleneck. Variants noted
      (S=8 needs extra sync; predictor won't help) — no retry. wt-72-d30.
- [x] T08 D06 — KILL (final, not promising). Guard PASS 9/9. Right-size reserves −449 MB but resting footprint 10.69→
      10.65 GB (noise). Lend INERT: smaller plan makes prefill lend MORE → Runtime.cpp:4011-4013 skips growExpertArena
      whenever slotsLent()!=0. tok/s +0.05 (inside spread, negative pair). Greedy identity PASS. Memory flat.
      Runtime-level 5-row scratch infeasible (bootstrap needs 40/128 rows). wt-72-d06.
- [x] T09 D20 — KILL (final, not promising). Guard PASS 8/8. Gen-stamp + R-row unit PASS + sabotage fail-as-expected;
      GDN phase-B correctly relabelled GUESS + dropped (can't be both work-saving and bitwise-identical). Greedy md5
      identical; tok/s median −0.02 (inside spread, 2/3 negative). Memory clean. wt-72-d20.
- [x] T10 D07 — KILL (final, refuted). Guard PASS. mincore census of experts.bin (47.6 GiB): resident file pages = 0
      bytes (positive control 4096/4096 resident works), so arena∩page-cache overlap = 0 MB < 300 MB gate. The "1.9 GB
      overlap" claim refuted — F_NOCACHE default means no duplicate. Swap run1 1401→5222 MB (cold load + 464 MB slot
      trace), confirmation flat; no pressure event. No engine change. Final, no retry.
- [ ] T11 D11 — next. T12–T16 — queued.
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
