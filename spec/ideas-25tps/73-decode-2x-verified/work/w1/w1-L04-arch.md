# L04 / archaeologist — lossless recoding on SSD: ZERO ideas survive

Scope: hunt half-built / flag-gated / 15 GB-tuned recoding or compression mechanisms in
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i`, and decide whether field-wise coding can beat generic zstd
for fewer bytes per miss at 10.7 GB.

Verdict: **no idea record is worth writing.** The dead-list kill of zstd (3.9%, `47-cache-99-bound/spec.md:23`;
`70/ideas/EXTREME_LOG.md:99` "lossless 1.016–1.019×") is not a failure of a generic codec — the
quant streams on disk are themselves at ~4 bits/nibble entropy. Field-wise entropy coding has nothing
to compress. Below: the archaeology findings and the offline measurements that close this lens.

## Archaeology findings (half-built mechanisms)

1. **Packed expert file is byte-identical, not recoded.** `ExpertStore.cpp:303-306`:
   `SPLASH_EXPERT_PACKED=<prefix>` → `<prefix>.bin` "Same bytes, read adjacent"; the `.idx` is a plain
   `src dst bytes` map (`ExpertStore.cpp:322-324`). It is shipped ON (`~/.kaplumba/bin/splash-chat:24`)
   and was built in the 15 GB era (8.36 GB arena, `47-cache-99-bound/spec.md:24`; spec 69 restore was
   flat, `F8c-a.md:54`). At 10.7 GB it still stores native GGUF bytes: the repack kernel decodes the
   native fields on every load (`gguf_repack.metal:195-208`, IQ3_S reads `qs` at +2+8j, `qh` at +66+j,
   signs at +74+4j, scale nibble at +106+j/2). There is no codec hook in this path.
   Measured `.idx`: 73,728 pieces; sizes 460800/524800/627200/704000/870400/921600 B, with 12,288 B
   alignment gaps between pieces (e.g. `0 921600`, `933888 921600`, …); gaps are not read.
2. **The one half-built recoding idea was already byte-checked and killed.**
   "IQ3_S scale-demultiplex (−7..−21% bytes, byte-check TEST RUNNING as v17)" at
   `70/ideas/EXTREME_LOG.md:42`. The v17 kill (`70/ideas/SHORTLIST.md:198-205`): scale copies are
   100% identical but whole-shard reduction only **2.56%** (4.10% bit-infeasible, true ceiling ~13.5
   B/group); only 14.1% of the shard is IQ3_S; **"On disk GGUF already stores one scale nibble/group →
   SSD read path sees 0% reduction."** Re-proposal condition required: none exists — GGUF layout is
   unchanged. Also killed: blob interning needs ≥50% duplicates, unique bytes 42.1/46.3 GB → ≤9%
   (`EXTREME_LOG.md:99`); byte dedup 0.0000% non-zero (`47/spec.md:22`).
3. **No dormant decompressor anywhere in the engine.** Case-insensitive grep for
   `zstd|ZSTD_decompress|LZ4_decompress|inflate|deflate|entropy/range/arithmetic cod` over
   `wt-59-t4i/runtime` and `splash-exact/runtime` (`.cpp/.hpp/.h/.mm/.metal`) returned **zero** hits.
   "Flip a flag to enable compressed reads" is not available.
4. Adjacent flag archaeology (not an L04 lever, recorded so nobody re-mines it): `SPLASH_PACKED_MERGE`
   (`PackedMerge.hpp:11-21`, Off/All/Speculative) is flag-gated OFF; killed because 0/24,576 reads are
   merge-eligible and the merged path measured 1,588 MB/s = 0.73× the 3,270 MB/s single preadv
   (`F8c-b.md:43`, `70/ideas/SHORTLIST.md:85-92`). At 10.7 GB it also fails the byte goal: merged reads
   include 12 KiB padding gaps per piece.

## Offline measurements — all MEASURED (raw-byte sample of the shipped packed file)

Method: Python stdlib only; `experts.idx` grouped by piece size; 6–16 pieces spread across each group;
`seek` + 32–64 KiB reads from `~/.kaplumba/models/splash-iq3-packed/experts.bin`; Shannon entropy
`-Σ p log2 p` over counters. No model/engine was loaded. Native block layouts from
`GgufFile.hpp:53` and `QuantFormat.h:32-38`; IQ3_S field offsets from `gguf_repack.metal:195-207`.

| stream | sample | H measured | ideal | entropy ratio |
|---|---|---|---|---|
| all bytes, Q2_0 pieces (460800 B) | 393,216 B | 7.561 b/B | 8 | 0.945 |
| all bytes, IQ2_S pieces (524800) | 393,216 B | 7.957 | 8 | 0.995 |
| all bytes, IQ3_XXS pieces (627200) | 393,216 B | 7.929 | 8 | 0.991 |
| all bytes, IQ3_S pieces (704000) | 393,216 B | 7.960 | 8 | 0.995 |
| all bytes, IQ4_XS pieces (870400) | 393,216 B | 7.837 | 8 | 0.980 |
| all bytes, IQ4_NL pieces (921600) | 393,216 B | 7.884 | 8 | 0.986 |
| IQ2_S `qs` 2-bit grid codes | 408,576 syms | 1.984 | 2 | 0.992 |
| IQ3_XXS `qs` 3-bit grid codes | 456,021 syms | 2.999 | 3 | 1.000 |
| IQ3_S `qs` 2-bit grid codes | 608,256 syms | 1.998 | 2 | 0.999 |
| IQ3_S scale nibbles (+106) | 14,256 nibbles | 3.992 | 4 | 0.998 |
| IQ3_S sign bytes (+74) | 57,024 B | 7.894 | 8 | 0.987 |
| IQ3_S grid: H(Xt|Xt−1) | 2-bit stream | 1.9975 | 2 | ~0 |
| IQ4_NL codes: H(Xt|Xt−1) | 4-bit stream | 3.9682 | 4 | ~0 |

Byte-share weighted ceiling for *any* field-wise entropy coder over expert bytes ≈ **0.7%**
(DERIVED from the table + `.idx` piece counts; IQ4_NL 36.6%, IQ3_XXS 21.7%, IQ2_S 21.4%, IQ3_S
14.3%, IQ4_XS 1.8%, Q2_0 4.2%). Higher-order structure is also absent: conditional entropy equals
first-order entropy to 3 decimals, which is why zstd -19's 3.9% is the whole story, not a codec artifact.

## Kill arithmetic (DERIVED, uses FACTS §Speed relation)

- At 0.7% fewer bytes: 472.6 → 469.3 MB/token (`FACTS.md:14`); wall = 14.76 + 0.142×469.3 =
  81.4 ms/token → **12.28 tok/s**, +0.09 vs 12.19 (`FACTS.md:20,24,12`) — inside the ±0.2–1.0
  cross-run spread (`FACTS.md:12`).
- Even an impossible 10% cut: 425.3 MB/token → 75.2 ms → 13.3 tok/s.
- 24.4 tok/s needs ≤174 MB/token (`FACTS.md:144`) = **−63% bytes**; measured entropy headroom is <1%.

## Dead-list check

Closest dead idea: "IQ3_S scale de-duplication / lossless slot compression" (`FACTS.md:117-119`,
`F8c-b.md:51,55`, `F8e-c.md:141`). Changed condition required by spec: a new measurement showing
field entropy ratio <0.75. Measured ratio is 0.98–1.00 on every field (table above) — condition fails
by a wide margin, so the kill stands.

## Cheapest offline test to re-open (NOT recommended as an idea)

Re-run the entropy script over the full 50.3 GB (streaming, <20 min) with a 2nd-order context model
over IQ3_S 9-bit grid indices. Kill gate: if weighted entropy ratio ≥0.90 on the full file, the lens
is closed permanently. Given 6-piece samples already at ≥0.99 and zstd -19 at 3.9%, this is expected
to fail; effort is better spent on L01/L02 (replacement / movable MB) or the overlap levers in
`FACTS.md:144-147`.

Confidence: **high** (zero ideas) — direct byte measurement on the exact shipped `experts.bin`, plus a
completed v17 kill of the only half-built recoding mechanism.
