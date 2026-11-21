# L45 — Compute-for-bytes trades (stance: contrarian)

## Frame attack (the three stance questions)

**What must be true for L45 to reach 24.4?** The frame is `wall_cycle = G + B·(1−f)/R`,
G = 32.73 ms fixed GPU+host, o ≈ 0 (no overlap), B = 971 MB/cycle, f = 0.301, R = 4.84 GB/s
(FACTS.md:128-135). Adding ΔG ms of recompute and saving a byte fraction x gives
`wall_cycle = (32.73+ΔG) + 971·(1−x)·0.1444`. Reaching 41.0 ms/token = 84.3 ms/cycle
(FACTS.md:32) requires `x = 0.632 + ΔG/140.2` (DERIVED from FACTS.md:131-134). So L45 only
helps if it (a) removes ≥63% of bytes while adding zero compute, and (b) every extra ms of
compute demands another 0.71 percentage points of byte cut. At today's o ≈ 0 there is no
free compute: the 32.73 ms of fixed work already sits outside the SSD-read window, and
"idle 22% of cycle is during GPU compute when no read is wanted" (`work/w0/w0-F8e-a.md:23`).
Recompute lands in exactly that idle window and is penalised 1:1.

**Which FACTS number makes it impossible?** Two. (1) The byte target: 24.4 needs ≤174 MB/token
from 472.6, a ÷2.72 cut (FACTS.md:33,144) — while the *entire* measured lossless-compression
headroom on these experts is 1.79–10.42% (`w0-F8b-a.md:18`; `w0-F8e-a.md:37`; `w0-F8c-b.md:55`).
(2) The representation: experts are already 2.25–4.5 bpw (DERIVED from FACTS.md:68-69:
IQ2_S 524800×8/1638400 = 2.56, IQ3_S 704000 → 3.44, IQ4_XS 870400 → 4.25, down Q2_0
460800 → 2.25, down IQ4_NL 921600 → 4.5). There is almost no redundancy left to trade
compute for; zstd gets 1.79–3.9%, xz 3.5%, byte-dedup 0.0000% nonzero duplicates
(`w0-F8b-a.md:18`, `w0-F8b-c.md:15`).

**The angle everyone missed:** the bytes here are not a *function* of other resident state —
they are irreducible lookup data (quantised weights + PLE embedding table, 26.8 GiB on SSD,
FACTS.md:71). "Recompute instead of read" needs a deterministic, cheaper-to-compute
replacement, and none exists. The one true compute-for-bytes idea was already killed:
"precompute per-expert outputs (W5): invalid — output depends on activations"
(`w0-F8e-a.md:16`, `ideas.md:140,164`). The only remaining recompute is lossless entropy
decoding, which is a format change (spec.md:16 forbids changing the compression format) and
has been measured too small. The only regime where added compute becomes free is h = 1
(overlap), which is *outside L45* (lens C), is uncalibrated, and on its own reaches only
14.7 tok/s; even h=1 + 6.69 GB/s + the 12.4% wasted-prefetch cut = 23.1 tok/s, still short
(FACTS.md:138-142). L45's only viable path is therefore conditional on a different lens's
unproven lever, and that lever alone still misses the target.

## Idea record (the single strongest L45 candidate, shown to fail)

### IDEA lossless field-wise expert decode fused into the GPU repack kernel
- lens / stance: L45 / contrarian (candidate presented as a bound proof, not a recommendation)
- mechanism: store expert gate/up/down on SSD in a lossless field-wise code (split IQ3_S
  grid indices from scales/signs, entropy-code each stream), and decode inside the existing
  staging→arena GPU repack kernel (FACTS.md:85) so the decode adds no extra dispatch or host
  sync. Arena stays full-precision decompressed bytes (4.969 GB unchanged), so the memory
  ledger is untouched; only SSD bytes/token fall.
- exact because: the transform is bit-exact — decoded IQ3_S/Q2_0 codewords equal today's
  bytes, so greedy tokens and the sampling distribution are unchanged. (Spec.md:16 still
  bars a compression-format change; this is a rules issue, not an exactness one.)
- memory delta: 0 MB in the 10.7 GB steady footprint (arena holds decompressed bytes);
  on-disk expert shards shrink by at most the measured 10.42%. Total unchanged.
- gain arithmetic: best measured lossless byte cut = 10.42% (split scale/code),
  zstd 8.45% (`w0-F8e-a.md:37`). Today's frame, ΔG = 0 (free decode, optimistic):
  B/cycle 971→870, wall_cycle = 32.73 + 870·0.1444 = 158.4 ms → 2.055/158.4×1000 =
  **12.97 tok/s** (DERIVED from FACTS.md:131-134), i.e. +6% inside spread. Best-case
  h=1 + R=6.69 + f=0.30 (uncalibrated, and needs lens C): wall_cycle = 0.870·0.699/6.69 =
  90.9 ms → **22.6 tok/s** (DERIVED from FACTS.md:144). Both < 24.4. Even x = 0.104 at
  ΔG = 0 leaves the required x = 0.632 unmet. The decode kernel cost (ΔG > 0) only worsens
  both figures.
- dead-list check: direct re-proposal of killed lossless compression (`w0-F8a-a.md:37`,
  `w0-F8e-c.md:141`; zstd 1.79%/8.45%, scale/code split 3.23%/10.42%) and of byte dedup
  (`w0-F8b-c.md:15`, 0.0000% nonzero dups). Changed condition claimed: goal is bytes/token,
  not the old 5 GiB memory target; but the byte fractions are identical and the new target
  (÷2.72) is *harder* than the old one, so the kill transfers unchanged. Also blocked by
  spec.md:16 "no change to ... compression format."
- cheapest offline test: on 256 MB of the on-disk expert shard (`w0-F8b-a.md:18` already did
  zstd/xz), measure field-wise entropy ratio per format; kill immediately if ratio > 0.40
  (need >60% cut at ΔG = 0). This needs no model load — it is a pure byte-count on disk.
  Already effectively answered: best measured ratio ≈0.90, 9× above the kill gate.
- confidence: low — measured headroom (≤10.42%) is 6× below the ≥63% byte cut required.

## Verdict

**0 surviving L45 ideas.** Every equation-level path is bounded or dead: recompute weights
(lossy / format change, ≤10.42% measured), precompute expert outputs (activation-dependent,
killed `w0-F8e-a.md:16`), recompute state/KV (0.23 GB total vs 472.6 MB/token — negligible),
and raise τ via more verify compute (rows cost more than τ gains; τ capped ≈2.38,
FACTS.md:25-29 and `w0-F8e-a.md:25-28`). L45 cannot contribute to 24.4; its only conditional
route requires lens C's uncalibrated h = 1, which itself tops out at 23.1 tok/s.
