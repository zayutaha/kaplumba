# w1-L09-lite — L09 (duplicate bytes across experts: shared scales, codebooks, identical blocks stored once), stance = literature

**Verdict: 0 surviving ideas.**

I read FACTS.md and the full dead list (README.md:28, `work/w0/w0-F8a/b/c/d/e`, `47-cache-99-bound/spec.md`, `70-sixteen-at-10gb/ideas/SHORTLIST.md`, `EXTREME_LOG.md`). Every exact dedup/interning mechanism the literature offers is either (a) already the shipped quant format, or (b) measured here at <3% of shard bytes and **0% of SSD reads**, which is the quantity that drives tok/s. What would create real duplicates — coarser quantisation or cross-expert weight tying — is a format/quality change forbidden by spec.md:28-29. No changed condition exists that would revive any kill.

## Literature survey — name / method / exact? / new here?

| Source | Method | Exact for us? | New here? / why killed |
|---|---|---|---|
| **GGUF K-quants (IQ2_S / IQ3_S / IQ3_XXS / IQ4_XS, IQ4_NL, Q2_0)** — llama.cpp 2023–26; our exact formats at FACTS.md:69 | Super-block scheme: one shared scale per group, global iMAT-chosen grid codebook, indices+signs bit-packed. "Shared scales/codebooks stored once" is the *definition* of this format. | It is our format; any "dedup" must reproduce the same bits. | **No — already shipped.** The 70 measurement confirms GGUF already stores one scale nibble/group, so scale de-dup changes **0% of SSD reads** (`70/SHORTLIST.md:198-205`, MEASURED). |
| **Deep Compression (Han et al., 2015): weight sharing + Huffman coding** | Replaces repeated weight values with a shared codebook + variable-length codes. Lossless w.r.t. the *quantised* values. | Yes in principle (bits round-trip), but… | Whole-shard entropy is already ~7.83 bits/byte; zstd -19 saves 3.9%, xz 3.5%; byte dedup finds **0.0000% non-zero duplicates** (`47/spec.md:22-23`, `w0-F8b-a.md:18`, MEASURED). Huffman can't beat the measured entropy ceiling. |
| **Weight interning / content-addressed dedup (e.g. ServerlessLLM-style chunk hashing; similarly "shared experts" in DeepSeek-V2/V3 / Mixtral)** | Hash full weight blocks; store one copy, reuse on hash hit. | Hash-equal blocks are bit-identical → exact. | **No duplicates exist to intern:** 2.1 GB sampled, only all-zero padding duplicates 1.5–1.8%, 64 KB blocks 0 dups (`47/spec.md:22`). The one shared expert already exists (sentinel 512, FACTS.md:66) and its bytes are already stored once. "Fold shared expert as K+1" is a routing/compute idea (+4–8% GUESS, `EXTREME_LOG.md:50`), out of this lens and unverified. |
| **SpQR / QTIP / EXL3 (2023–26)** — see `w0-F8e-a.md:37`, `w1-L04-lite.md` for full treatment | Field split + Huffman / trellis code / learned codebook at rest. | **No** — these are *new lossy formats*; greedy tokens and the sampling distribution would change on our IQ3_S arena. | Forbidden by spec.md:15-16,28-29. The field-wise trick is also already measured: split scale/code gave 3.23%/10.42% only (`w0-F8e-a.md:37`, MEASURED). |
| **Offload engines: MoE-Infinity, Fiddler, EdgeMoE, ExpertFlow, PowerInfer-2, LLM-in-a-Flash, Klotski, DAOP, fMoE** (L35 list, FACTS.md:114-115) | Expert placement / prefetch / sparsity-based partial load. | Their wins come from sparsity or scheduling, not from removing duplicate bytes. | None is a byte-dedup method; they route to lenses A/C and are already on the dead list (prefetch/prediction kills, FACTS.md:114). |

## Why the dead-list kills hold at 10.7 GB (numbers, not re-proposals)

- **Byte dedup of experts** — KILL: 0.0000% non-zero duplicates over a 2.1 GB sample; only all-zero padding (1.5–1.8%) repeats; zstd -19 = 3.9%, xz = 3.5%, ~7.83 bits/byte (`47/spec.md:22-23`; `w0-F8b-a.md:18`; `w0-F8b-b.md:17`; `w0-F8b-c.md:15`). MEASURED.
- **IQ3_S scale de-duplication (Xdecode-04)** — KILL: scales are 100% identical copies but whole-shard reduction is only **2.56%** (4.10% with a 16→12 B repack that is bit-infeasible: 4 words hold 108 real bits, 12 B = 96); only 14.1% of the shard is IQ3_S; GGUF stores 1 nibble/group on disk so **SSD read reduction = 0%** (`70/SHORTLIST.md:198-205`; `w0-F8c-a.md:81`; `w0-F8c-c.md:74`). MEASURED. The EXTREME_LOG "scale-demultiplex −7..−21%" line is an **unverified TEST RUNNING (v17) estimate** (`EXTREME_LOG.md:43`) contradicted by the completed measurement — do not build gain on it.
- **Within-cycle read dedupe** — KILL: correctly grouped duplicates 0.00% (naive 23.2% was a prefill artifact), ceiling 0.48% (`w0-F8c-a.md:74`; `w0-F8b-a.md:6`). MEASURED.
- **Lossless slot compression / blob interning** — PARTIAL but gated at +30–60% **only if entropy ratio <0.75**; measured compression is ~0.98 bits/byte ratio (zstd 3.9%), so the gate fails (`EXTREME_LOG.md:43`; `w0-F8c-b.md:55`). DERIVED from MEASURED entropy.
- **Duplicate-expert interning** — PARTIAL "+10–25% if any duplicates" (`EXTREME_LOG.md:50`; `w0-F8c-b.md:63`) — condition fails: 47 measured 0 duplicates. KILL by measurement.

## Gain arithmetic (why even a perfect result would miss 24.4)

FACTS.md:14 gives 472.6 MB/token and 196.5 reads/token; target is ≤185 MB/token (FACTS.md:33). A byte-level dedup that shrinks the on-disk shard but not the read stream leaves **B** and **f** unchanged in the calibrated model `wall_cycle = G + B·(1−f)/R` (FACTS.md:131), so gain = 0. The only dedup with a measured byte number is scale de-dup at 2.56% of shard and 0% of reads (`70/SHORTLIST.md:200-202`): if even that 2.56% reached reads, DERIVED 472.6 × 0.9744 = 460.5 MB/token → 14.76 + 0.142 × 460.5 = 80.2 ms/token → 12.47 tok/s, i.e. **+0.28 tok/s, ~1/43 of the required +12.2**. With the actual 0% read effect, gain is exactly 0. Labels: DERIVED from MEASURED inputs.

## Cheapest offline test (would it even be worth revisiting?)

A single pass over the saved shard with `47-cache-99-bound/evidence/dedup.c` already answers it: count non-zero duplicate 64 KB blocks across the full 51.15 GB (FACTS.md:70), not just the 2.1 GB sample, and across layers. If the count is ~0 (47's sample strongly predicts this), interning is dead with certainty. No model load, no build, <20 min. **Sabotage check:** inject one duplicated block and confirm the counter jumps — otherwise the counter is not live.

## Confidence

**High** that L09 contributes nothing: three independent measurements (47 byte dedup, 70 scale de-dup, 70 read dedupe) all show either ~0% real duplication or 0% read-path effect, and the only literature mechanism that would create duplicates is a forbidden format/quality change. The one PARTIAL item (shared expert folded as K+1) is out of lens, unmeasured, and its shared expert is already resident.
