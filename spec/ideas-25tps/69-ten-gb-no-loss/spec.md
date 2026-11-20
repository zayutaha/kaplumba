# 69 — 10 GB resident, no speed or quality loss

## Goal
Run the chat model at **≤10.0 GB steady phys_footprint** (peak ≤10.5 GB) with **sampled multi-turn tg/s and TTFT
within noise of today's ~14.5 GB config** (spec 60/62 baseline: steady 14.36–14.56 GB, peak ~15.1–15.2 GB,
server tg/s ~15.6, expert arena ~8.3 GiB / ~4200 slots). Output must be token-identical (greedy) / distribution-exact.

## Why we think it is possible (the user's observation)
User reports ~10 GB → only ~2 tok/s lost. So ~4.5–5 GB of RAM buys ~13% speed: most extra arena slots hold
experts that are rarely or never reused before eviction (kept share ~74–75%, spec 60 t5b). The cost is not the
RAM, it is *which* bytes sit in it and *how late* the rest arrive. Hypothesis: (a) part of the 14.5 GB is not
expert cache at all and is reclaimable for free; (b) a smarter, smaller cache + earlier prefetch can recover
the 2 tok/s.

## Non-goals / restrictions
- No quality loss: no re-quantization, no expert dropping/skipping, no lower-bit experts, no KV quantization.
- No new hardware (AGENTS §8). No Python in product code. Single user only.
- No speedup may raise memory (memory-must-decrease). Prefill-800 +500 MB exception does NOT apply here.
- All model runs via bench_common/gpujob.py; ABAB interleaved, medians + spread.

## Requirements
- R1 **Memory ledger**: every MB of the 14.5 GB and the 10 GB configs attributed (arena, dense weights,
  shared/always-on weights, embeddings/lm_head, KV/SWA, draft model, prefill scratch, SSD state cache,
  Metal heap slack, OS page cache double-copies, host buffers). Sum within 3% of /usr/bin/time -l footprint.
- R2 **Speed-vs-arena curve**: tg/s, TTFT, kept%, ready%, SSD bytes/token at arena = 3, 4, 5, 6, 7, 8.3 GiB
  (ABAB, multi-turn sampled). Locates the knee and reproduces the user's "10 GB, −2 tok/s" point.
- R3 **Free reclaim** (non-arena bytes that do not affect speed), candidates, each measured separately:
  - prefill scratch / staging buffers held after prefill → release or alias into arena during decode;
  - embedding table fully resident → read only touched rows (mmap / on-demand);
  - duplicate copies (same expert bytes in OS page cache + arena; host staging copy + GPU copy);
  - Metal heap / allocator slack and over-sized fixed buffers;
  - draft model and its buffers (523 MB) — keep only if it pays its RAM in tok/s at the 10 GB point.
- R4 **Smarter small cache**: at the 10 GB arena size, raise kept% via next-use-aware eviction
  (SlotRecycler::setNextUse / router-lookahead) and protect hot experts; target kept% at small arena ≥ today's
  kept% at 8.3 GiB.
- R5 **Earlier, precise prefetch**: raise ready% at small arena (cross-layer/cross-cycle router lookahead)
  without extra wasted bytes (prefetch waste ≤ today).
- R6 **Slot density**: bytes per slot = exactly expert payload (no padding/alignment waste, no per-slot
  metadata in GPU memory); report slots per GiB before/after.

## Acceptance criteria
- A1 Steady footprint ≤10.0 GB, peak ≤10.5 GB (/usr/bin/time -l, 1k/2k/8k + multi-turn), 0 MB swap growth.
- A2 Sampled multi-turn tg/s median ≥ baseline median − spread; TTFT turn 1 and follow-up not worse.
- A3 Greedy token-identical on the ident suite; sampled distribution-exact (same RNG path).
- A4 Every claimed saving has a sabotage check (AGENTS §3) and a ledger line.

## Open questions (for the user)
- Q1 Where was the "10 GB, −2 tok/s" run? (not found in spec notes — which flag/arena size?)
- Q2 Is "10 GB" Activity Monitor "Memory" (= phys_footprint) or "Real Memory"? We gate on phys_footprint.
- Q3 If 10 GB is reached with −0.5 tok/s left, accept or keep iterating?
- Q4 May the draft model be dropped if it costs more RAM than it repays?

## Amendment A1 (2026-11-20, worker findings wt-59-t4i FINDINGS §7–8)
Facts: 10 GB point = arena 4.24 GB / 2016 slots (2.1 MB/expert), 10.5 tok/s, hit 39.7 %, 436 reads/token
(frozen stack 262/token, arena ~2.2x). Page cache holds ~7 GB of expert files *outside* phys_footprint.
Corrections:
- C1 "decode is disk-wait end to end" is NOT proven: 0.22 ms/read = wall ÷ reads, so reads × 0.22 = wall is
  circular. Reads run ~8 in parallel (23.9 s service in 3.05 s wall). Proof needed: GPU-busy vs wall from a
  trace, plus a sabotage run (+X µs per read → wall must grow ~proportionally).
- C2 "disk reads" mixes real SSD reads with page-cache hits. Split them (fincore/mincore before read, or
  per-read latency histogram) before any capacity conclusion.
- C3 The 10 GB figure hides ~7 GB of page cache: real RAM use ≈ 17 GB. Ledger (R1) must report
  footprint AND file-backed expert pages; acceptance counts both.
New requirement:
- R7 **Zero-copy page cache**: mmap the expert file and wrap page-aligned ranges with
  newBufferWithBytesNoCopy (llama.cpp's weight path), so experts already in page cache are used in place
  instead of copied into an arena slot. One copy of each expert in RAM instead of two; the 7 GB page cache
  becomes usable cache. Measure: hit%, reads/token, tg/s, footprint + file-backed RAM, ABAB vs A.
  Risk: page faults on GPU access to non-resident pages stall the GPU → must pre-touch (madvise WILLNEED)
  from router lookahead; layout must be page-aligned (re-pack file if not; lossless).

## Amendment A2 (2026-11-20, user)
Q2 answered: "10 GB" = the kaplumba process's **Memory** column in Activity Monitor (= phys_footprint,
/usr/bin/time -l "peak memory footprint"). Gate A1 is on that number.
Guard against hiding memory: the per-app number excludes clean file-backed pages, so R7 (zero-copy mmap) would
lower it by moving bytes into the file cache. Therefore A1 also requires **system "Cached Files" + footprint
not higher than the 10 GB arena-4.2 point (~17 GB)**, and 0 MB swap growth. Report both every run.

## Amendment A3 (2026-11-20, user: "do not stop until 100% done, same speed as 15 GB")
### New fact (T2 sweep, evidence/t2/sweep)
Below a 7.9 GiB arena, block isolation (per-layer slot pools) is impossible, so the engine falls back to ONE
shared pool. shared4950: 9.5 tok/s vs isolated baseline 14.8 tok/s (−5, not −2). A shared global pool should
cache *better* than partitioned pools, so this is a **shared-mode defect, not a capacity limit**. Non-arena
footprint 5.69 GB; fixed bytes 260 MiB.
### Budget arithmetic (gate A1 = Activity Monitor Memory ≤ 10.0 GB)
arena + non-arena ≤ 10.0 GB. With non-arena 5.69 → arena ≤ 4.3 GB. Each GB cut from non-arena (R3) is a GB
more arena. Target split: non-arena ≤ 5.0 GB, arena ≥ 5.0 GB.
### Requirements added
- R8 **Find why shared mode is slow**: diff shared vs isolated at the SAME arena size where both fit (≥7.9 GiB):
  lookahead/prefetch enabled? ("lookahead needs packed index"), decode lane/batch width, eviction policy,
  reader concurrency, lock contention, hit%, reads/token. Root cause with evidence before any fix.
- R9 **Isolation below 7.9 GiB**: either fix shared mode to ≥ isolated speed, or make isolated pools work at
  small arena (smaller per-block slot counts, hot-layer-weighted split). Pick by measurement.
### Completion rule (binding on every agent working this spec)
1. "Done" = A1–A4 ALL measured PASS at the same time, on one build, ABAB ≥3 pairs vs the 15 GB isolated
   baseline (14.8 tok/s). Nothing else is done. Partial wins are logged and the work continues.
2. Allowed stop reasons ONLY: (a) done; (b) the user explicitly waives; (c) a hard blocker that needs a user
   decision. In case (c), write the question in implementation_notes.md and ask. Do not stop for any other reason.
3. A failed idea is never a stop. Required: root cause written down, then 1–2 targeted variants
   (explore-ideas-properly), then the next rung of the ladder below.
4. Never write "realistically can't reach 100 %" as a conclusion. Write the measured gap and the next rung.
5. After every rung: update tasks.md + implementation_notes.md + commit, then continue immediately.
### Ladder (order; loop back to the top with the new numbers after the last rung)
L1 R8 root-cause shared slowdown → L2 R9 fix/replace → L3 R3 non-arena cuts (prefill scratch, KV trim, heap
slack, embeddings, draft model) and give the bytes to arena → L4 R4 next-use eviction → L5 R5/R7 prefetch +
zero-copy → L6 combined gate T6. If T6 fails: record the gap per metric and restart at the rung with the
largest measured lever.
