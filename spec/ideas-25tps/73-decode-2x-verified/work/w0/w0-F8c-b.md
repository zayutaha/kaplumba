Dead list — DECODE-speed ideas only, sources: 67-decode-2x discussion (all rounds), 68, 69, 70 (LOG / EXTREME_LOG / SHORTLIST). Verdicts: KILL = rejected by a number, DONE = shipped win, PARTIAL = mechanism/ceiling verified or unmeasured-at-engine-level. Paths are repo-relative.

| idea (short) | verdict | the number that killed it / decisive number | source path:line |
|---|---|---|---|
| 67: wider verify rows | KILL | +6% yielded tokens for +19% cycle time (123.41 ms base) | spec/ideas-25tps/67-decode-2x/discussion/00-fable-decode-answer.md:27 |
| 67: more demand read bandwidth (reader knobs) | KILL | busy 2.96→3.30 GB/s but bytes 239→287 MB, wait 80.5→85.6 ms | 67-decode-2x/discussion/00-fable-decode-answer.md:19-20 |
| 67: longest-piece-first in demand batch | PARTIAL | est 0.86 ms/cycle, never measured → 15.4–15.7 tok/s | 67-decode-2x/discussion/00-fable-decode-answer.md:22 |
| 67: drafter writes attn output in projection order (drop proposalQkv reorder) | PARTIAL | est 0.42 ms, never measured | 67-decode-2x/discussion/00-fable-decode-answer.md:23-24 |
| 67: skip now.groups→again.groups copy on deferred retries | PARTIAL | est 0.27 ms, never measured | 67-decode-2x/discussion/00-fable-decode-answer.md:25 |
| 67: condition later draft guesses on first sampled guess | PARTIAL | GUESS 5% success; 3.0 tokens/143.41 ms = 20.9 tok/s alone (+5 draft +15 verify ms) | 67-decode-2x/discussion/01-codex-answer.md:9 |
| 67: residency-biased proposal (union of reads across rows) | KILL | 87% oracle applies only to draft-only misses, assumes zero acceptance cost; needs 70 MB exposed reads gone | 67-decode-2x/discussion/01-codex-answer.md:13,15 |
| 67: release cold experts to GPU as reads finish (per-arrival compute) | KILL | 30.7 tok/s is weakest assumption; whole MoE GPU bucket only 16.7 ms; each extra host step ~3.5 ms/cycle | 67-decode-2x/discussion/01-codex-answer.md:21 + 70-sixteen-at-10gb/ideas/LOG.md:17 |
| 67: bigger/clustered reads for co-missing experts (co-access ordering) | KILL | 4 MiB rate 4.70→7.71 GB/s but transfer-only saving 1.4 ms at 4.70; spec 31 killed direct-to-arena (repack needed) | 67-decode-2x/discussion/02-answer.md:3,5 |
| 67: better drafter (fine-tune) | KILL | held-out yield 2.3809→2.3749 (flat); 2.164 verified rows cap yield at 2.164 | 67-decode-2x/discussion/02-answer.md:7 |
| 67: tree / sibling verify branches | KILL | MB/emitted 93 (auto) vs 259 (all); cycles 112→237 ms; free-rider 1–5% | 67-decode-2x/discussion/02-answer.md:9 |
| 67: more cache slots | KILL | +2.30 GB → LRU hits 75.0→81.1% replay | 67-decode-2x/discussion/02-answer.md:11 |
| 67: harvest 113 MiB state staging into slots | KILL | 15.25→16.02 tok/s but identity unverified; later 5-pair retest net 0 | 67-decode-2x/discussion/02-answer.md:11 + 03-answer.md:3 |
| 67: deeper lookahead / two-layer scoring | KILL | +11 MB/token, decode −8%; one-layer 73%P/70%R no speed; two-layer 63%/64% | 67-decode-2x/discussion/03-answer.md:5 |
| 67: early submit before deferred wait | KILL | 8.22 ms ceiling → MEASURED −0.5% throughput | 67-decode-2x/discussion/03-answer.md:5 |
| 67: learned eviction tie-breaker / online replacement policy | KILL | Hawkeye +0.43–0.51 pp; per-layer resizing +2.2% (<5% gate); real 1-cycle predictor 80.5% vs Belady 87.0%; defense +1% | 67-decode-2x/discussion/04-answer.md:1,7 |
| 68: learned proofreader between drafter and target | KILL | oracle top-8 τ 4.13@W5 → 24.0 tok/s (+58%), but learned held-out −1.0% vs as-is best (+9.5% vs live); precision switch +5.6–8.5% cannot overcome cand-0 base rate; no T4 | spec/ideas-25tps/68-draft-proofreader/tasks.md:5,17 |
| 69: page-cache L2 flags (SPLASH_EXPERT_READ_CACHE + SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES) | DONE | A median 9.14 → B 10.855 = +1.72 tok/s, identical footprint; wired into splash-chat | 69-ten-gb-no-loss/implementation_notes.md:113,283-299 |
| 69: R7 zero-copy mmap arena + mlock | KILL | 5.7 GB footprint at full speed but mlock pins 9.26 GB Wired; system wired 17.60 GB, swap 5.53 GB — INVALID | 69-ten-gb-no-loss/implementation_notes.md:236-247 |
| 69: R7 file-backed arena without mlock | KILL | 5.72 GB footprint but −7% speed (8.38 vs 8.97 tok/s), host work +21%; Metal wires file pages anyway (17 GB wired) | 69-ten-gb-no-loss/implementation_notes.md:256-270 |
| 69: next-use / router-lookahead eviction (R4/R5) | KILL | Belady 74.2% vs LRU 53.0% @2362 slots (21.1pp) but all causal policies captured 0–0.5 pt; hybrid H=48=56.8% vs H=0=56.2%; 1-block lookahead = 0 | 69-ten-gb-no-loss/implementation_notes.md:129-169 |
| 69: per-block isolation at 10 GB | KILL | shared LRU 53.0% vs per-block 48.2% @2362; isolation worth ~0.5 tok/s, not 5 | 69-ten-gb-no-loss/implementation_notes.md:29-32,147-149 |
| 69: SPLASH_PACKED_MERGE=1 | KILL | single run 13.09 but ABAB×2 11.95/11.52 < control | 69-ten-gb-no-loss/implementation_notes.md:335,338 |
| 69: SPLASH_SSD_READERS=16 / AHEAD=12 | KILL | 12.48 vs 12.09 baseline = noise | 69-ten-gb-no-loss/implementation_notes.md:336 |
| 69: SPLASH_PREFETCH_LIMIT=16 | KILL | 12.41 = noise | 69-ten-gb-no-loss/implementation_notes.md:337 |
| 69: restore/rebuild packed experts.bin as speed lever | KILL | 12.09 vs 12.34, no gain | 69-ten-gb-no-loss/implementation_notes.md:317-323 |
| 69: replacement-policy change (ARC/LRFU) | KILL | LRU 11.21, ARC 10.45, LRFU hl32 12.31, default 12.1–12.5 → default best | 69-ten-gb-no-loss/implementation_notes.md:347-348 |
| 69: --verify-rows all | KILL | fails at load: recycler 46 slots < 790 keys; auto required | 69-ten-gb-no-loss/implementation_notes.md:353-355 |
| 69: SPLASH_EXPERT_TOKEN_TABLE=3 | KILL | 11.91 vs 12.19 tok/s, rejected | 69-ten-gb-no-loss/implementation_notes.md:383-385 |
| 69: NonMma decode (SPLASH_MOE_TILE=nm) | KILL | 9–23% slower in splash-moe-nonmma-decode | 69-ten-gb-no-loss/implementation_notes.md:356 |
| 69: 15 GB config / +~3.6 GB arena to reach 15 tok/s | KILL | 14.84 tok/s @ 15.91 GB but user rejected (memory rule) | 69-ten-gb-no-loss/implementation_notes.md:364-382 |
| 69: buy speed with more slots | KILL | 2,736-slot cache binding; ~4,464 slots (≈+3.6 GB) needed | 69-ten-gb-no-loss/implementation_notes.md:340-345 |
| 69: 3 GiB arena point | KILL | floor 4711 MiB (shared) / 7901 MiB (isolated) — point does not exist | 69-ten-gb-no-loss/implementation_notes.md:25-26 |
| 70: generation stamp vs sort+unique in prepare() | PARTIAL | 275,029→5,074 ns/command (270 µs, 98.2%) but synthetic; real bound size unmeasured | 70-sixteen-at-10gb/ideas/SHORTLIST.md:19-28 |
| 70: released-prefill arena growth (memory-layout #1) | KILL | configured_memory_limit_bytes=0 so patch is no-op; change only if configured==hardBudget | 70-sixteen-at-10gb/ideas/SHORTLIST.md:35-41 |
| 70: cost-min verify width per cycle | KILL | 49.18→48.42 ms/token = 1.55% < 3% bar; W never ≥4 | 70-sixteen-at-10gb/ideas/SHORTLIST.md:47-50 |
| 70: skip unused verify rows in dense projections | PARTIAL | 96.88% cycles <8, 17.7% ALU (2.66 ms) but fixed tile cost; DRAM-cold GPU A/B needed | 70-sixteen-at-10gb/ideas/SHORTLIST.md:57-64 |
| 70: sample/accept only R verify rows | PARTIAL | 0 token mismatches in 1e6 draws; R<8 in 100% cycles; speed NOT measured | 70-sixteen-at-10gb/ideas/SHORTLIST.md:70-81 |
| 70: expert-major packed file (file-cache #2) | KILL | 0/24,576 merge-eligible now; implemented merged path 1,588 MB/s = 0.73× (SLOWER) | 70-sixteen-at-10gb/ideas/SHORTLIST.md:85-92 |
| 70: within-cycle read dedupe | KILL | 0.00% real duplicates (23.2% is prefill artifact); ceiling 0.48% | 70-sixteen-at-10gb/ideas/SHORTLIST.md:94-98 |
| 70: one-alignment-per-slot padding | KILL | 0.0224% waste (gate 1%); slot-major would ADD 26.9 MB | 70-sixteen-at-10gb/ideas/SHORTLIST.md:99-101 |
| 70: cycle-phase victim predictor (cache #1) | KILL | evict-MAX 10.74%, evict-MIN 53.12%, no P effect (constant added → rank unchanged) | 70-sixteen-at-10gb/ideas/SHORTLIST.md:103-109 |
| 70: verify acceptance levers (accepted-mass k, value-a-row, q^β) | KILL | τ=3.1394 uniform optimal; best variants ≤+0.0038% (seed-flipping) | 70-sixteen-at-10gb/ideas/SHORTLIST.md:111-117 |
| 70: SSD need-by deadlines / spec→demand promotion | KILL | spec bytes <1 ms life = 0.0000% under 100 ms deadline; cancelled-then-reread = 0 | 70-sixteen-at-10gb/ideas/SHORTLIST.md:119-126 |
| 70: demand reads bypass page cache | KILL | warmed-at-demand delta=0; overall +0.118pp at measured cap but −16.3 to −34.2pp at larger caps | 70-sixteen-at-10gb/ideas/SHORTLIST.md:128-136 |
| 70: idle refill (I3) | KILL | +0.012 pt primary, 5-seed −0.002 pt, best +0.598 pt < 3 pt; inverted-vote sabotage gives same gain | 70-sixteen-at-10gb/ideas/SHORTLIST.md:138-146 |
| 70: IQ3_S scale de-duplication (Xdecode-04) | KILL | 2.56% shard reduction (4.10% repack bit-infeasible); GGUF stores 1 nibble/group → SSD read path 0% | 70-sixteen-at-10gb/ideas/SHORTLIST.md:198-204 |
| 70: resident-expert self-drafting (new self-drafter) | PARTIAL (possible KILL) | τ 2.84→5.53 (1.94×) @W8 but step-time uncounted (≥8 extra forwards); break-even κ≈1.8×; prior phase-2 KILL 0/180 tokens fully resident | 70-sixteen-at-10gb/ideas/SHORTLIST.md:173-184 + ideas/EXTREME_LOG.md:10-20 + spec/ideas-25tps/README.md:9 |
| 70: exact small-levers stack | KILL | +0.2% measured, +4.9% generous ceiling | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:24,93 |
| 70: Belady-gap causal policies | KILL | all causal policies captured 0–0.5 pt of 21-pt gap; minimum waiver +4 GB | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:41,87 + 69-ten-gb-no-loss/implementation_notes.md:168 |
| 70: lossless slot compression / blob interning | PARTIAL | +30–60% only if entropy ratio <0.75 (unmeasured); lossless halve-bytes 1.016–1.019× | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:43 |
| 70: IQ3_S scale-demultiplex | PARTIAL | −7..−21% bytes, byte-check still running (v17) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:43 + SHORTLIST.md:205 |
| 70: pre-issue all 48 layers' reads | KILL | +35% but needs +52.8 GB residency | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:45 |
| 70: persistent kernel (one command buffer + reader events) | PARTIAL | +3–5% only; host gap 5.8 ms/cycle | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:44 |
| 70: cross-cycle shadow reads / side arena | KILL | +30% ceiling needs ≥50% of 66 ms wait overlapped + 150–250 MB side arena | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:46 |
| 70: device-side acceptance kernel | PARTIAL | 48.4 tok/s ceiling, projected/unmeasured | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:47 |
| 70: fp16 transcode of experts | KILL | needs +9 GB, changes 82–88% of scale products (hard NO) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:48 |
| 70: shared expert folded as K+1 | PARTIAL | +4–8% (est) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:50 |
| 70: duplicate-expert interning | PARTIAL | +10–25% if any duplicates (unmeasured) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:50 |
| 70: top-k 10→6 / 3→2 bpw / layer skip | KILL | +20–60% but quality waiver; attention-only layer skip +0.9% KILL | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:50,54,85-86 |
| 70: isolated pools at same footprint | PARTIAL | +0.5 tok/s at same footprint | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:52 |
| 70: occupancy / wave-SG-register sweeps | KILL | decode already 95% of 203 GB/s ceiling; sweeps inside noise; only batch M≥2 (batch-1 waiver) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:56-57 |
| 70: decode attention (split+reduce, GQA, window mask) | KILL | ≤0.03% / 0% / 0%; attention only 2.5% of step; QSA inexact | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:58-59 |
| 70: GDN state-cell store skip / cap-aware tail trim | PARTIAL | 1–3% / 1–4% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:60 |
| 70: sampler single-pass top-K / sparse penalty | KILL | −50% sampling work ≤2% E2E; sparse ≤1% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:62 |
| 70: combine algebra (zero-weight elision, column blocking) | KILL | ≤0.23% / ≤0.5% engine; fp32 tree KILL (inexact) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:64 |
| 70: coalescing / pre-aligned 3-bit state | KILL | 3.6× GEMV needs ~64 GB; lm_head alignment ≤5–10%; all same-byte ≤8% GEMV | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:66 |
| 70: 4-way row split / idle-lane lookahead / reveal-refine | PARTIAL | +15–25% / +25–55% / +31–68% DERIVED-GUESS; T(W) unmeasured (T8 stopped) | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:68-69 |
| 70: CPU scheduling (reader P-core, EDF, persistent repack) | KILL/PARTIAL | +30–60%/+20–40%/0–25% but all need "no overhead margin" waiver, none measured | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:70 |
| 70: allocator shared byte arena / host-step fusion | PARTIAL | +20% unproven (waives retained-pool); 48→1 host steps ≤4.7%; zero-host ceiling +15.5% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:72-73 |
| 70: sibling candidates in idle lanes | PARTIAL | τ 1.95→3.14 (+61%); +31% tok/s CONDITIONAL at flat union (+0.43–1.3 GiB if state copied), T(W) unmeasured | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:19,68,74 |
| 70: causal prefetch / hot-set pinning / token table | PARTIAL | causal prefetch +30–50%; hot-set pinning 1.6× measured (recovers topic-switch loss, not new gain); token table <30% alone | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:76,79 |
| 70: full GPU residency | KILL | +30.7 GB physically impossible; banking free bytes +5–6%; timing-aware prefetch 99.4–100% hits offline but throughput unmeasured | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:80 |
| 70: defrag | DONE | +22.8% live, already applied | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:82 |
| 70: 54% unused speculation simply off | KILL | net −5.4% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:83 |
| 70: certified expert skipping | KILL | 30.4% traffic gate UNMET | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:84 |
| 70: expert-major format repack | PARTIAL | +50% est, needs read microbench ≥3.5 GB/s; 3-bit repack lossy (13/16 bits dropped) KILL; trellis alignment startup-only 0.07 s | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:91-92 |
| 70: any single small change to reach 30% | KILL | SSD ceiling 15.3 tok/s; NO single small change reaches 30% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:88-89 |
| 70: sequential stopping / R-rows only | PARTIAL | +1–5% | 70-sixteen-at-10gb/ideas/EXTREME_LOG.md:35 |

Notes:
- FACTS.md §Dead: NOT FOUND (spec/ideas-25tps/73-decode-2x-verified/FACTS.md absent). No killed idea from my sources was re-proposed as new.
- CONFLICT (page cache): README.md:~39 says "page-cache double-copy — engine already uses F_NOCACHE" (KILL), and 69 implementation_notes.md:71-81 first logged "no gain", but that test was invalidated (flags absent in binary, :87-93); controlled ABAB then gave +1.72 tok/s and was SHIPPED (DONE). SHORTLIST.md:128-136 separately KILLs "demand reads bypass page cache" — different direction (bypass demand vs enable F_RDAHEAD speculative warm); not the same idea.
- CONFLICT (Belady geometry): 04-answer.md:3 cites LRU 75.0% / Belady 87.6% at 93 slots (15 GB point); 69 implementation_notes.md:130 cites LRU 53.0% / Belady 74.2% at 2,362 slots. Same trace, different slot count — do not mix.
- Self-drafter is the only τ-passing candidate but its throughput is UNMEASURED and step-time uncounted (EXTREME_LOG.md:14-20); treat as possible KILL, not a win. README.md:9 phase-2 KILL (0/180 tokens fully resident) is the earlier resident-only-pass variant.
- NOT FOUND: spec 08 co-access ordering replay result; spec 30 sibling-route byte curve; any engine-level (GPU/model) speed measurement for the 70 SHORTLIST VERIFIED/PARTIAL items — all are CPU-only so far.
- Fable's 3 small ideas (00-fable 1-3) have no kill — they were simply never measured; classified PARTIAL with their GUESS ms.
- Skipped as prefill/TTFT-only per assignment: 70 LOG #3 (all), #17 typeahead items, right-size prefill scratch, 70 SHORTLIST zero-remainder type-ahead (:148-157) and type-ahead d≥33 (:188-195), and the entire EXTREME_LOG prefill-agents section (:95-159).
- Merge note: "release cold experts on arrival" (01-codex / 03-answer) folded into one row; "next-use eviction" (69 R4/R5, 70 cache #1) and "belady-gap causal policies" (EXTREME) are cross-referenced but distinct mechanisms.
- All numbers above are MEASURED or DERIVED as labelled in their source; none are my guesses.
