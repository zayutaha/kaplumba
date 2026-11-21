# F8d — DECODE dead list (sources: 71/70 SIXTY_LOG + SIXTY_SHORTLIST, 72 tasks + notes)

Path aliases used below (all repo-relative):
`SL` = `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY_LOG.md`
`SS` = `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`
`T72` = `spec/ideas-25tps/72-sixteen-live-tests/tasks.md`, `N72` = `spec/ideas-25tps/72-sixteen-live-tests/implementation_notes.md`
`T71` = `spec/ideas-25tps/71-sixty-killtests/tasks.md`, `N71` = `spec/ideas-25tps/71-sixty-killtests/implementation_notes.md`

| idea (short) | verdict | the number that killed it | source path:line |
|---|---|---|---|
| D01 Lossless BF16 exponent coding | KILL | ≤~0.06 GB saving vs 0.45 GB target (DERIVED); Q8_0 already 1.06 B/val vs lossless ~1.34 B/val | SL:14-22 |
| D02 Drafter shares target embedding/LM head | DONE | 0 bytes reclaimable — draft manifest has NO embed/LM-head tensor; draft logits already use TARGET head | SL:24-30; SS:116 |
| D03 Lower-bit drafter (4/3-bit) | KILL | 8-bit A/B τ 2.276→2.349 flat, tg/s +2% <gate, footprint +0.17 GB (MEASURED); projections already AF4G64 4-bit | SL:32-39 |
| D04 Shrink reserve + lane state to high-water | PARTIAL | no kill yet; gate: KILL if slack <150 MB (512 MiB reserve + 0.276 GB lane); ceiling ~1.8% (GUESS) | SL:41-49; T72:53 (T13 queued) |
| D05 Use only lanes that are used | KILL | arena FIXED 4950M/2362 slots for 1/2/4 lanes → 0 bytes reclaim; 2 lanes −0.205 tok/s (inside spread) (MEASURED) | T72:26-29; N72:114-120; SL:51-58 |
| D06 Right-size prefill scratch + lend gap | KILL | −449 MB reserved but footprint 10.69→10.65 GB (noise); lend inert (grow skipped when slotsLent()!=0); tok/s +0.05 inside spread (MEASURED) | T72:34-37; N72:129-135; SL:60-68 |
| D07 Arena/page-cache exclusive victim cache | PARTIAL | no kill yet; gate: KILL if mincore overlap <300 MB; 1.9 GB overlap unmeasured; prior page-cache 7.25% hits and 7–7.5% SLOWER than F_NOCACHE | SL:70-77; N72:8-11; T72:41 (T10 queued) |
| D08 Admit only experts to page cache | DONE | ~100% of cacheable bytes already experts; Cached Files 4.29 GB tracks 5.463 GB arena; marginal ~0 | SL:79-85; SS:116 |
| D09 Byte-weighted eviction across layouts | KILL | ≤+1.07 hit-pt/+2.2% vs +3 pt/+5% gate; spec 48 +0.1 pt/+1.6% inside spread (DERIVED/MEASURED) | SL:87-93 |
| D10 Cache per projection (down only) | KILL | down-only reads ≥57% of expert bytes vs 25% whole-LRU / 12% whole-Belady → 2.3–4.6× MORE reads (DERIVED) | SL:95-101 |
| D11 Resident one-pass proofreader | PARTIAL | no kill yet; gate: KILL if 8-row forward >25 ms or τ <1.3×; offline τ 2.84→5.53 = 1.94× passes (DERIVED/GUESS) | SL:103-110; SS:64-67; T72:51 (T11 queued) |
| D12 Layer-skip self-draft in GPU idle | PARTIAL | no kill yet; real spare headroom only ~3–6 ms/cycle (not "75% idle"); gate KILL if <1.3× (GUESS) | SL:112-119; T72:55 (T15 queued) |
| D13 Abort rows mid-forward by miss cost | KILL | 1.55% ms/token gain < 3% bar; rows 5–7 already unverified in ~94% of cycles (DERIVED) | SL:121-126 |
| D14 Overlap-biased proposal q̃ (spec 32 V2) | KILL | ≤8.8% of draft misses addressable, ≤6.5% of bytes, ~2% realistic < +3% bar (DERIVED); duplicate spec 44 | SL:128-133; README.md:28-30 |
| D15 Sibling branches under byte budget | KILL | union 21.8→45.5 distinct experts (2.09×) for 2→8 rows; +0.5–0.6 GB/cycle budget blown (DERIVED/MEASURED) | SL:135-141 |
| D16 N-gram rows where DFlash agrees | KILL | τ +0.03% to −6% (spec 02/23); gate self-defeating — zero new acceptance, +1 row ~22 ms | SL:143-148; SS:122 |
| D17 Draft next block during last-layer disk waits | KILL | P(all accepted) top-1 111/3154 = 3.52%, k8 7.17% < 25% threshold (MEASURED/DERIVED) | SL:150-155 |
| D18 Check reader-thread cores E vs P | KILL | readers self-assign P-core QoS; fix already in commit 48c38bc; ceiling ~zero (GUESS) | SL:157-162 |
| D19 Re-measure SSD ceiling now | KILL | rand2m medians 6.47/6.70/6.69 GB/s < 6.875 gate by ~3%; even 6.94 → 15.3 tok/s < 16 (MEASURED) | T72:23-25; N72:109-113 |
| D20 Bundle VERIFIED small items | KILL | only 2/3 actually VERIFIED; tok/s median −0.02 (inside spread, 2/3 negative) (MEASURED) | T72:38-40; N72:136 |
| D21 Expert L2 in reclaimable page cache | DONE | already shipped: +1.72 tok/s flags wired into splash-chat:33-35; marginal payoff now 0 (MEASURED) | SL:178-184; N72:8-11; SS:116-118 |
| D22 Memory-pressure-elastic arena | KILL | +2.3 tok/s only at +~4 GB (forbidden 15 GB config); swap +86–134 MB; grow/shrink mechanism already exists | SL:186-191; SS:104-110 |
| D23 Measure I1 (lend +0.8 GB scratch) | KILL | +0.39 tok/s inside spread with negative pair; peak +1.8 GB beyond waiver; arena grow→shrink each turn (MEASURED) | T72:17-19; N72:93-99; SL:201-223 |
| D24 Bytes-aware drafter fine-tune | KILL | duplicate: τ −0.26%, NO-GO, "Don't repeat it" spec 68:20; forbidden retrain | SL:225-230; README.md:28 |
| D25 Drafter routing head | KILL | perfect-predictor ceiling ≤6.5% of bytes (~2% realistic) < +3% bar; adds resident weights; forbidden retrain | SL:232-238 |
| D26 Reach 4,464 slots by any mix | KILL | 4,464 slots = rejected 15 GB config (14.45–14.84 tok/s at 15.1–15.9 GB); at 10.7 GB need ~4.1 GB free, #1–#10 reclaim ≤~1.9 GB | SL:240-247 |
| D27 Persist hot set across restarts | KILL | warmed-resident-at-demand delta = 0; no LRFU/serialization; all reads F_NOCACHE | SL:249-255 |
| D28 Cost model to rank A vs B | KILL | cost model already exists T(W)=62.35+21.95·W ms; its only ranking use 1.55% < 3%; fit unidentifiable | SL:257-263 |
| D29 Spend reclaimed bytes on miss-heavy layers | DONE | already ships static non-uniform 48-layer slot table (58–143 slots); per-block 48.2% < shared 53.0% at 2362 slots | SL:265-270; SS:124 |
| D30 PLE gather fully off critical path | KILL | hit 0.435→0.485 (+5pp) but tok/s A 9.095 vs B 9.055, paired −0.11 inside spread 0.80; stage p50 unchanged 2.048 ms (MEASURED) | T72:30-33; N72:121-128; SL:272-279 |
| HF MoE-streaming blog ideas (slot pool, bounded LRU, next-layer prefetch, 3-bit experts, early commit) | DONE | all already in engine or already tested here; new bits are PyTorch-MPS artifacts; parity ~13.9 tok/s on M5/12 GB vs our ~12 on M4 Pro/4.95 GB; no GPU run | N72:80-84; T72:12-13 |

Notes:
1. Verdict mapping for the requested scheme: **DONE** = already shipped in engine; **PARTIAL** = survived offline kill tests, live gate still open (queued in 72); **KILL** = dead by offline arithmetic/duplicate/waiver or by a 72 live A/B. Source verdict set is KILL/SURVIVES-NEEDS-LIVE/WAIVER-REQUIRED (71 spec.md:5-7; N71:18; T71:75 — 43/16/1 overall).
2. Of the 16 decode+prefill survivors, 72 live-tested these 6 decode ideas into KILL: D05, D06, D19, D20, D23, D30. Four decode survivors remain queued → PARTIAL: D07 (T10), D11 (T11), D04 (T13), D12 (T15). D22 is the lone WAIVER-REQUIRED, mapped to KILL (needs the repeatedly-refused +4 GB).
3. T72:42-50 is a stale duplicate queue block (repeats already-done T02–T10); only T11–T16 at T72:51-56 are genuinely queued. Verdicts above use the completed top block (T72:5-40) and N72.
4. File-cache decision (N72:8-11) declines all Cached Files expansion: reinforces D21 as-is and blocks any page-cache revival of D07/D27; only the free D07 mincore census is allowed.
5. Cross-check consistent with `spec/ideas-25tps/README.md:28-30`: "drafter fine-tune ×4" kills D24; "page-cache double-copy (engine already uses F_NOCACHE)" kills D07/D21/D27; "free-rider branches (+1–5%)" kills D15.
6. FACTS.md §Dead NOT FOUND — no `FACTS.md` exists yet in `spec/ideas-25tps/73-decode-2x-verified/` (rule 7's "once it exists" condition not met).
7. D19 is informational (SSD ceiling gate for "Bucket C"), included because it gates decode ideas; P-prefixed ideas (prefill/TTFT-only) intentionally excluded per assignment.
8. All numbers are transcribed from the cited files with their labels preserved (MEASURED for live A/Bs, DERIVED for offline arithmetic, GUESS for untested gates); this helper re-measured nothing, loaded no model, built nothing and wrote no files.
