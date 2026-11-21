# L03 Lossless compaction of experts in RAM — stance: physicist (w1-L03-phys)

Verdict: **L03 cannot reach 24.4 tok/s. Zero surviving ideas.** The lens fails on two independent
physics facts: (1) the lossless compaction that exists on these exact bytes is ~4% (at most ~21%
unverified), but reaching the byte target needs ~59%; (2) even an impossible stack of
21% compaction + perfect oracle replacement + zero decode tax lands at 23.3 tok/s < 24.4.
Decoding on every *hit* adds a compute tax that the byte saving cannot cover. All gain arithmetic
below uses only FACTS.md numbers (LENSES.md:3) plus cited external measurements.

## 1. Bound: the most this lens can give (DERIVED from FACTS)

**Calibration and constants.** `ms/token = 14.76 + 0.142·MB/token` (FACTS.md:22,24 — flags-ON
marginal cost); 24.4 tok/s = 41.0 ms/token ⇒ **≤185 MB/token** (FACTS.md:32-33). Today: 472.6 MB/token,
81.85 ms/token, 12.19 tok/s, hit 52.0%, routed 409/token, 196.5 reads/token, τ 2.055
(FACTS.md:12-15). `MB/token = 409·(1−h)·2.405` with avg read 2.405 MB (FACTS.md:70). Arena
4738 MiB = 2362 slots × 2.006 MiB (FACTS.md:53). Required hit for 185 MB/token =
`1 − (185/2.405)/409` = **81.19%** (DERIVED; reproduces L01 §1).

**Step A — compaction needed just to reach the byte bar with a real policy.**
Offline cache curve @2362 (69 `implementation_notes.md:127-134`, MEASURED sim validated by
LRU@4464 = live 15 GB hit): LRU 2362→53.0%, 3000→59.8%, 4000→70.6%, 6000→82.6%.
Interpolating the 4000–6000 segment (0.006 pp/hit per slot) to h=81.19%:
N = 4000 + (81.19−70.6)/0.006 = **5765 slots** (DERIVED). That is 2.441× today's arena, i.e.
each expert must shrink to 2362/5765 = 0.410 of its slot — **59.0% lossless compaction required**
(DERIVED). This is *before* any decode tax and assumes the hit→byte link actually pays (see §2).

**Step B — lossless compaction that actually exists on these bytes (all cited).**
- zstd −19 −long=27: **3.9%**; xz −9e: **3.5%** on a 256 MB sample; packed layout has no block
  period, ~**7.83 bits/byte** (47 `spec.md:22-23`, MEASURED).
- Apple Compression, reversible byte-shuffle, all 216 cases bitwise round-trip + sabotage caught:
  best weighted ratio **c = 1.0091x = 0.90%**; LZFSE 1.0007x (64 `x1-report.md:5,7`, MEASURED).
- IQ3_S scale de-duplication: scale copies are 100% identical (609,792/609,792 groups) but whole
  shard reduction only **2.56%** (4.10% theoretical 16→12 B repack is bit-infeasible: 4 words hold
  108 real bits vs 96); IQ3_S is only 14.1% of the shard; GGUF already stores one scale nibble/group
  so the SSD read path sees **0%** (70 `SHORTLIST.md:198-205`, MEASURED + sabotage-backed).
- Byte dedup: **0.0000%** non-zero duplicates (47 `spec.md:22`, MEASURED).
- "Lossless slot compression +30–60%" carries the precondition entropy ratio < 0.75 (70
  `EXTREME_LOG.md:43`); MEASURED field entropy is 7.68–7.93 bits/byte for grid/code fields = ratio
  0.96–0.99, and 5.96–6.63 only for the small fp16-scale fields (64 `x1-report.md:5`). Precondition
  **fails**. Generic lossless is 1.016–1.019x, unique bytes 42.1/46.3 GB → ≤9% dedup
  (70 `EXTREME_LOG.md:99`).
- The only >10% claim — IQ3_S scale-demultiplex "−7..−21% bytes, byte-check TEST RUNNING as v17"
  (70 `EXTREME_LOG.md:42`) — is **UNVERIFIED**: verify70/v17 is not on disk (searched), and the same
  v17 verifier is the one that REJECTED scale dedup (70 `SHORTLIST.md:205`). Treat −21% as a GUESS ceiling.

Credible maximum ≈ **4%** (zstd); absolute unverified ceiling 21%. Required 59%. **Shortfall 3–15×.**
The information-theoretic reason is in `QuantFormat.h:157`: IQ3_S is 110 B / 256 elements = 3.4375
bpw, with signs, qh and the per-group scale already packed into plane0; the grid/code fields carry
7.68–7.93 bits/byte of order-0 entropy, so there is no large lossless redundancy left to remove.

**Step C — the generous double-bound.** Grant the impossible: 21% compaction (→2362/0.79 = 2989 ≈
3000 slots), *perfect* oracle replacement (Belady@3000 = 79.8%, 69 notes:127-134), and a free decoder.
Then MB/token = 409·0.202·2.405 = **198.7**, wall = 14.76 + 0.142·198.7 = **42.97 ms** ⇒
**23.27 tok/s** (DERIVED). Even this stack of three impossible conditions misses 24.4 by 1.1 tok/s.
With a real policy instead of oracle (LRU@3000 = 59.8%): MB = 395.4, wall 70.91 ms ⇒ **14.1 tok/s**.

**Step D — the decode tax (GUESS, flagged).** Compaction is decoded inside the matvec on **every
routed access (409/token, FACTS.md:15)**, but it only saves bytes on **misses (~196/token,
FACTS.md:14)** — a 2.09:1 unfavourable ratio. MoE kernels cost 16.68 ms/cycle @15 GB (FACTS.md:43)
for 409×τ = 840 routed experts/cycle (FACTS.md:15) × 2.006 MiB/slot ≈ 1.65 GiB/cycle ⇒ ~99–106 GB/s
effective (DERIVED). A decoder that writes a full 2.006 MiB per routed expert would add ~+16.7
ms/cycle ≈ **+8.1 ms/token** at that rate; a fully fused in-register decode avoids the write stream
but still adds field-demux ALU on ~2× more accesses than it saves, plausibly **+2–4 ms/token**
(GUESS — needs a kernel microbench; no number on disk). The 4% case buys only 2.9 ms/token, so
even the low end of the tax makes it net-negative.

## 2. Realisable part ≈ 0 (likely net-negative)

Best measured compaction (zstd 3.9% → 2460 slots): hit 53.0% + 98×0.01066 = 54.04%, MB/token
452.1, wall 78.96 ms, **12.66 tok/s = +0.47 (+3.9%)** (DERIVED, before decode tax). Two facts erase
even this: (a) the D30 null — console hit +5 pt with MB/token flat (450→452) and tok/s flat
(FACTS.md:25, FACTS.md:114) — shows hit-rate gains do not pay at this config because READ_CACHE=1
makes the OS page cache a de-facto L2 (FACTS.md:87-88); (b) the decode tax of §2D exceeds +0.47.
Realisable L03 gain: **0 to −1 tok/s**. There is no buildable exact path from this lens to 24.4.

## 3. Idea records

**Zero surviving ideas** (LENSES.md:19). Reason: §1A shows 59% lossless compaction is required while
all measured methods give ≤4% and the only unverified claim gives ≤21%; §1C shows even 21% + oracle
+ free decode = 23.3 tok/s < 24.4; §1D shows the decode tax is charged on 2.1× more accesses than
the misses it saves; §2 shows the one measured hit-rate change at this config paid zero tok/s.
Proposing any variant of scale dedup/demux would re-propose items already on the dead list
(70 `SHORTLIST.md:198-205` KILL, `EXTREME_LOG.md:42` PARTIAL-unverified) without a verified changed
condition: the byte-check that could supply one is NOT FOUND on disk.

**Dead-list check (explicit, per WORKER-RULES §7).** Checked: `ideas-25tps/README.md:28-30`
(zstd/KQuant dead); `47-cache-99-bound/spec.md:22-23` (byte dedup 0%, zstd 3.9%, xz 3.5%);
`70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:106-110` (D22 memory-elastic, waiver); `72/tasks.md:23-40`
(D19 SSD ceiling, D05/D06/D23 nulls); FACTS.md §Dead (FACTS.md:111-122). Closest kill is idea 47
"byte dedup / lossless compression of experts" (KILL, 0% dups / 3.9% zstd) and idea 70 "IQ3_S scale
de-duplication" (KILL, 2.56%, SSD 0%). **Changed condition since the kill: none.** Box, model,
format and arena are identical; scale-demux's byte-check is unavailable, not newly passing.

**Rule note for coordinator (do not resolve here).** spec.md:16 forbids "any change to quantisation
or compression format"; L03 as defined in LENSES.md is bit-level field recoding decoded in the
matvec. If scale-demux were ever byte-verified, whether it counts as a forbidden format change is a
user decision, not a helper decision. It is moot at 4–21% anyway.

**Cheapest offline test (if the coordinator wants a definitive kill, not a build).** From an expert
shard on disk (no model load), (1) re-run the reversible field split + order-0 entropy of
`64/x1-report.md:5,7` on the *repacked arena* layout, not GGUF, and report bits/byte; kill if code
fields > 7.5 bits/byte (needs < 0.75 ratio for any material slot gain). (2) If it clears, replay
`69…/t3/oracle/routes.jsonl` at N = 2362 and N' = 2362/(1−c) slots with the same `(block,expert)`
LRU (69 notes:123-134) and convert hit→tok/s with the FACTS relation; kill unless N' ≥ 5765.
No model, no build, <20 min.

## Confidence
**High** in both bounds: §1A/C are pure arithmetic on coordinator-checked FACTS numbers (§1A
reproduces L01's 81.19% threshold; §1C is a clean 23.3 < 24.4 result), and §1B is five independent
MEASURED compression results with the only outlier unverified. **High** that realisable gain ≈ 0:
D30 null + decode charged on hits + no changed condition since the kills.

## Verdict to coordinator
Do not fund L03. Its entire gain channel (more slots → higher hit → fewer SSD bytes) is already
known not to pay at this config (D30), and the underlying bytes are incompressible (~7.9 bits/byte).
The 185 MB/token bar needs a ÷2.56 byte cut that no exact in-RAM recoding can provide; spend the
kill/verification budget on bytes-per-miss (L04) and tokens-per-byte (L10–L16) instead.
