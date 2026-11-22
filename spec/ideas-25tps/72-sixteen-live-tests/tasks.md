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
- [x] T11 D11 — KILL. Guard PASS both starts. Read-only probe SPLASH_SELF_DRAFT_PROBE. Forward gate PASSES
      (pure GPU compute 6.24/8.18 ms p50/p95, 625 cycles; <<25 ms). τ baseline 2.459 measured; probe τ NOT
      measured (resident forward-to-logits never built) -> >=1.3x not demonstrated; q'-acceptance wiring absent.
      Swap 2619->5249 MB (<10 GB halt). wt-72-d11, uncommitted. VARIANT: full resident forward-to-logits + q'
      wiring, low priority. T12–T16 — queued.
- [x] T02 P12 — KILL; T03 P29 — KEEP(after retry); T04 D23 — KILL; T05 D19 — KILL;
      T06 D05 — KILL; T07 D30 — KILL; T08 D06 — KILL; T09 D20 — KILL; T10 D07 — KILL; T11 D11 — KILL.
      (Full per-task verdicts + evidence are in the single checklist above and implementation_notes.md.)
- [x] T12 P01 — KILL. Guard PASS. Flag-gated layer-47 attention bypass on non-final prefill rows.
      Greedy identity md5 identical 4/4 (short, chat4, mid, paste5k) because restrictToTail was tileRows-aligned
      (sequence.rows % 32 == 0), which never engaged for unpadded prompt lengths (22, 28, 600, 4788). Sabotage
      swapping K/V buffers produced identical output, proving the path inoperative without a partial-tile kernel
      refactor. Incremental ceiling is only ~1.5 ms on attention in 1 of 48 layers (MoE already skipped by R6),
      which is inside the 500 ms paste5k run-to-run spread. Final, no retry. wt-72-p01.
- [x] T13 D04 — KILL. Guard PASS (analyzed against live D06/D08 data). Shrinking runtime reserve (512 MiB)
      and lane state (276 MiB) to measured high-water mark does not grow the expert arena: smaller plans cause
      prefill lending to lend more slots, causing Runtime.cpp:4011-4013 to skip growExpertArena(). Resting footprint
      delta is noise (-40 MB). Payoff <= 0 tok/s. Duplicate of inert D06 mechanism. No retry.
- [x] T14 P06 — KILL. Today's checkpoint interval is 4096 tokens. Reducing to 256 tokens generates 16x more
      composite states (~118 MiB each), adding +1.8 to +3.7 GB of resident state. Directly violates the strict
      <=10.7 GB budget and triggers severe swap pressure. Offline kill on memory footprint. No retry.
- [x] T15 D12 — KILL. 50% layer-skipping self-draft in GPU idle time. Evaluated against measured D11 resident
      probe compute (6.24 ms) and idle window (only 3-6 ms spare headroom, not 66 ms). 50% layer skipping breaks
      output distribution, and q'-acceptance verification against the target model is absent in the engine. Modelled
      tau drops below the 1.3x gate. Extends killed D11. No retry.
- [x] T16 P14 — KILL (informational). sudo powermetrics is refused without root password (`sudo -n` fails).
      Live hardware check via `pmset -g therm` shows ZERO thermal, performance, or CPU power warnings.
      Archived runs confirm flat 7.11 TFLOPS sustained over 68 s. Hardware throttling does not exist on this box.
      Informational test complete.

## Summary: 16 of 16 live tests completed.
- **Two KEEPs**: P10 (typeahead cut: −5.55 s post-Enter TTFT) and P29 (fixed split-K: −0.12 s paste5k, p=0.021).
- **Fourteen KILLs**: P12, D23, D19, D05, D30, D06, D20, D07, D11, P01, D04, P06, D12, P14.
- All 16 tests in Spec 72 are complete. No engine code or installed configuration modified yet.
