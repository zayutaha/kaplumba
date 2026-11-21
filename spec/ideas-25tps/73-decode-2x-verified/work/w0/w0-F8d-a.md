Source aliases (full paths): **SL**=`spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY_LOG.md`; **SS**=`.../SIXTY_SHORTLIST.md`; **72T**=`spec/ideas-25tps/72-sixteen-live-tests/tasks.md`; **72N**=`.../implementation_notes.md`.

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| D01 Lossless BF16 exponent coding | KILL | Q8_0 already 1.06 B/value vs exponent ~1.34; saving ≤~0.06 GB ≪ 0.45 GB goal | SL:15-22 |
| D02 Drafter shares target head | DONE | draft manifest has no embed/LM-head tensor → 0 bytes reclaimable | SL:24-30 |
| D03 Lower-bit drafter | KILL | already AF4G64 4-bit; 8-bit A/B τ 2.276→2.349, +2% < gate, footprint +0.17 GB | SL:32-39 |
| D04 Shrink reserve+lane state to high-water | PARTIAL | 0.537+0.276 GB fixed plans; ceiling ~1.8% @150 MB; KILL if slack<150 MB; T13 not run | SL:41-49; 72T:53 |
| D05 Use only used lanes | KILL | premise stale: 1 lane already default, arena FIXED 4950M/2362 slots for 1/2/4 → 0 reclaim; 2 lanes −0.205 tok/s | 72N:114-120; 72T:26-29 |
| D06 Right-size scratch + lend | KILL | −449 MiB reserve but footprint 10.69→10.65 noise; lend INERT (Runtime:4011-4013); +0.05 tok/s inside spread | 72N:129-135; 72T:34-37 |
| D07 Victim cache (arena/page-cache) | PARTIAL | page cache 7.25% hits, 7–7.5% slower than F_NOCACHE; KILL if overlap<300 MB; T10 not run | SL:70-77; 72T:41,50 |
| D08 Admit only experts to page cache | DONE | ~100% of admitted page-cache bytes already experts; Cached Files 4.29 GB vs arena 5.463 GB | SL:79-85 |
| D09 Byte-weighted eviction | KILL | prior replays ≤+1.07 hit-pt/+2.2% (<+5%); spec48 +0.1pt/+1.6% inside spread | SL:87-93 |
| D10 Cache per projection (down-only) | KILL | down-only ≥57% expert bytes vs 25% LRU/12% Belady → 2.3–4.6× more reads | SL:95-101 |
| D11 Resident one-pass proofreader | PARTIAL | τ 2.84→5.53 (1.94×) offline PASS; 25 ms step gate unmeasured; KILL if >25 ms; T11 not run | SL:103-110; 72T:51 |
| D12 Layer-skip self-draft in idle | PARTIAL | spare 3–6 ms/cycle, not 66 ms; KILL if gain<1.3×; T15 not run | SL:112-119; 72T:55 |
| D13 Abort rows by miss cost | KILL | cost-min-W 1.55% ms/token <3% bar; rows 5–7 already unverified ~94% (mean 2.32) | SL:121-126 |
| D14 Overlap-biased q̃ | KILL | dup spec44: ≤8.8% of misses/≤6.5% of bytes, ~2% <+3% bar | SL:128-133 |
| D15 Sibling branches under byte budget | KILL | union 21.8→45.5 experts (2.09×) 2→8 rows; +0.5–0.6 GB/cycle at W=8; τ ~1.10× | SL:135-141 |
| D16 N-gram rows where DFlash agrees | KILL | dup spec02/23: +0.03% to −6% τ; gate → zero new acceptance, +1 row ~22 ms | SL:143-148 |
| D17 Draft next block in disk waits | KILL | P(all accepted) 3.52% top-1 / 7.17% k8 <25%; speculative block discarded 93–96% cycles | SL:150-155 |
| D18 Check reader-thread cores | KILL | readers already self-assign P-core QoS; fix shipped (commit 48c38bc); premise false | SL:157-162 |
| D19 Re-measure SSD ceiling | KILL | 6.47/6.70/6.69 GB/s all <6.875 gate by ~3%; Bucket C dead; even 6.94→~15.3 tok/s | 72N:109-113; 72T:23-25 |
| D20 Bundle VERIFIED small items | KILL | GDN phase-B relabelled GUESS+dropped; greedy md5 same; tok/s −0.02 inside spread, 2/3 neg | 72T:38-40 |
| D21 Expert L2 in reclaimable page cache | DONE | +1.72 tok/s already banked + wired into splash-chat; marginal 0; real cache 7.25% hits, 7–7.5% slower | SL:178-184; SS:117 |
| D22 Memory-pressure-elastic arena | PARTIAL | mechanism exists; +2.3 tok/s only at +~4 GB (forbidden), swap +86–134 MB; waiver-blocked | SL:186-191; SS:106-110 |
| D23 Measure I1 (lend +0.8 GB) | KILL | +0.39 tok/s inside spread (neg pair); grow→shrink each turn; peak +1.8 GB beyond waiver | 72N:93-99; SL:201-223 |
| D24 Bytes-aware drafter fine-tune | KILL | dup: τ −0.26% NO-GO; q-reweight ≤0.0038%; dead×4; waiver retrain | SL:225-230 |
| D25 Drafter routing head | KILL | ceiling ≤6.5% bytes (~2%) <+3%; adds resident weights; waiver retrain | SL:232-238 |
| D26 Reach 4,464 slots | KILL | =reverted 15 GB config (15.3/15.6 tok/s @15.57 GB); at 10.7 GB need free ~4.1 GB, reclaim ≤1.9 GB | SL:240-247 |
| D27 Persist hot set across restarts | KILL | no LRFU (only {Arc,Lru}); warmed-at-demand delta 0; all reads F_NOCACHE | SL:249-255 |
| D28 Cost model to rank A vs B | KILL | model exists T(W)=62.35+21.95·W ms; only ranking try 1.55% <3%; unidentifiable fit | SL:257-263 |
| D29 Spend bytes on miss-heavy layers | KILL | static 48-layer slot table ships (58–143 slots); per-block 48.2%<shared 53.0%; hard caps −4.8pp | SL:265-270 |
| D30 PLE gather fully off critical path | KILL | hit +5pp (0.435→0.485), reads −10%, but tok/s A 9.095 vs B 9.055, paired −0.11 in spread 0.80 | 72N:121-128; 72T:30-33 |
| P23 Protect decode cache during paste | KILL | protect N=16 hit ≤2 pt, tok/s 8.65 vs 8.80 (−0.15 inside spread), TTFT +12.7%/+10.5% | SL:455-460 |

Notes:
1. Scope: DECODE-speed / tg/s ideas only. P01–P22 and P24–P30 (prefill/TTFT/pp/s-only) skipped; P23 included because its kill metric is decode tok/s.
2. Verdict legend: KILL=dead; DONE=already shipped/banked (re-proposal redundant); PARTIAL=survives / needs live / waiver-blocked.
3. Conflict: D05,D06,D19,D20,D23,D30 were SURVIVES-NEEDS-LIVE in SS but resolved KILL by spec-72 live tests — final verdict is the live KILL.
4. D23 appears twice in SL (original SURVIVES at :193-199 + later spec-72 LIVE KILL at :201-223); use the live KILL.
5. Duplicate clusters merged: D01/D03/spec43; D14=spec44; D16=spec02/23; D21/D27/P25 page-cache; D26=reverted 15 GB config.
6. Still-open PARTIAL: D04 (T13), D07 (T10), D11 (T11), D12 (T15) queued but not run in spec 72; D22 waiver-blocked.
7. NOT FOUND: 72N never appended the T09 D20 result — it exists only in 72T:38-40.
8. No sabotage-backed "N/N covered" claim exists in these sources (AGENTS §3); all numbers are agent findings, not coordinator-verified or built.
9. Spec-71 totals 43 KILL / 16 SURVIVES / 1 WAIVER (71/tasks.md:75); spec 72 converted most survivors to final KILLs, leaving D04/D07/D11/D12/D22 open.
10. No new-hardware or memory-increase idea is included; D22/D26 explicitly failed on the forbidden +~4 GB 15 GB config.
