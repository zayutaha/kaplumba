# L09 — Duplicate bytes across experts (shared scales, codebooks, identical blocks) stored once
Lens L09 / stance physicist. Read mode; no files touched except this report.

## 1. Bound first — the most this lens can give

All inputs are MEASURED facts from FACTS.md or cited source files; arithmetic is DERIVED.

Target: 12.19 → 24.4 tok/s = 81.85 → 41.0 ms/token (FACTS §What 2x requires:32).
At the BASE-effective marginal cost 0.142 ms/MB (FACTS §Speed relation:24), closing the gap needs
−40.85 ms/token = **−287.6 MB/token = −60.9% of the 472.6 MB/token read today** (FACTS §Baseline:14).

L09 can only reduce bytes that are *duplicates*. Enumerate every duplicate class and bound it:

| duplicate class | measured duplicate fraction | on SSD read path? | source |
|---|---|---|---|
| Grid/codebook tables | n/a — **already stored once** as `constant constexpr` in the kernel binary | n/a | `wt-59-t4i/runtime/metal/abi/QuantTables.h:15-17,87-94` (CODE) |
| Non-zero identical expert/weight blocks | **0.0000%** (2.1 GB sample; 64 KB sample 0 dups) | 0% | `47-cache-99-bound/spec.md:22` (MEASURED) |
| All-zero padding in repacked slots | 1.5–1.8% of shard, but it is slot padding, not weight bytes | 0% (GGUF has no such padding) | `47-cache-99-bound/spec.md:22` (MEASURED) |
| IQ3_S replicated scales | 100% of copies identical; **2.56%** of whole shard (bit-feasible ceiling ≈2.2%) | **0% — GGUF already stores one scale nibble/group** | `70-sixteen-at-10gb/ideas/SHORTLIST.md:200-204`; `gguf_repack.metal:196-207` (MEASURED/CODE) |
| Same expert read twice (spec+demand) | **0.00%** real (median (spec+demand)/full = 1.00); ceiling 0.48% | 0 MB/token | `41-lost-and-duplicate-reads/implementation_notes.md:9-10`; `70/ideas/SHORTLIST.md:96-98` (MEASURED) |

**Absolute upper bound, granting the physically impossible case that every one of those duplicate bytes
were on the SSD read path and removable:** D ≤ 0.000 + 0.018 + 0.0256 ≈ 0.043 of bytes/token
→ ≤ 20.3 MB/token → 20.3 × 0.142 = 2.88 ms/token saved → 78.97 ms/token → **≈12.66 tok/s (+3.9%)**
(DERIVED; optimistic in every direction). That is 4.3% / 60.9% ≈ **7% of the byte cut 2x requires**.
L09 cannot reach 24.4 under any reading of its own numbers.

**Realisable bound: 0.** Every measured duplicate class sits at 0% on the SSD read path, so
ΔB_SSD = 0 → Δtok/s = 0 (DERIVED from the "on SSD?" column).

## 2. The only realisable residue — and why it is still below the keep bar

The one non-zero number (2.56% scale replication) exists only in the **repacked arena format**, not on
disk: `gguf_repack.metal:196-207` reads one scale nibble per 32-element group and replicates it into each
repacked output word. Packing it once would be bit-exact (same dequant value), but it changes two kernels
(repack + MoE matvec) and only buys arena capacity:

- 2.56% × 4.969 GB arena = **127 MB** (DERIVED; assumes arena format mix ≈ shard mix; bit-feasible ceiling 2.2% → 109 MB).
- 127 / 2.006 MB per slot = +63 slots → 2425 slots (+2.7%) (DERIVED).
- Hit curve: LRU 53.0% @2362 → 74.2% @4464 (FACTS §Cache simulators:91) gives log-slope ≈33.3 pt/ln(N);
  Δhit ≈ 33.3 × ln(2425/2362) ≈ **+0.87 pt** (GUESS — curve-shape assumption).
- reads/token 409×0.480 = 196.3 → 409×0.4713 = 192.8; Δ = −3.5 reads × 2.405 MB = −8.4 MB/token
  → ×0.142 = **+1.2 ms/token → +0.18 tok/s** (DERIVED/GUESS).

+0.18 tok/s is inside the BASE cross-run spread of ±0.2–1.0 (FACTS §Baseline:12) and below the +3% keep bar
used in the 70 kills. Even doubling the curve-slope assumption gives <+0.4 tok/s. Not worth a two-kernel change.

## 3. Dead-list check (required before proposing)

Closest dead ideas, all already killed with numbers:
- **47 byte dedup / lossless compression** — KILL, 0.0000% non-zero dups, zstd 3.9% / xz 3.5% (`w0-F8b-a.md:18`; `47/spec.md:22-23`).
- **70 IQ3_S scale de-duplication (Xdecode-04)** — KILL, 2.56% shard, 0% SSD, 16→12 B bit-infeasible (`w0-F8c-a.md:81`; `70/SHORTLIST.md:198-205`).
- **70 within-cycle read dedupe** — KILL, 0.00% real duplicates, 0.48% ceiling (`w0-F8c-c.md:67`).
- **41 h2 duplicate expert reads** — KILL, 0 MB/token (`w0-F8b-a.md:6`).
- **70 duplicate-expert interning** — PARTIAL only "+10–25% *if any* duplicates (unmeasured)" (`w0-F8c-b.md:63`);
  premise refuted by 47's 0.0000% measurement.
- **page-cache double-copy** — already dead (`ideas-25tps/README.md:30`); and growing Cached Files is forbidden by spec R7/Non-goals.

**What changed since the kill? Nothing that matters.** Same weight file, same GGUF format, same repack kernel,
same 48-layer model. The arena is smaller (2362 vs 4464 slots) but the dedup ratio is a property of the
*weights*, not of cache size; the only second-order effect (a byte saved is a slightly more valuable slot)
was priced above at +0.18 tok/s. No re-proposal is justified.

## 4. Ideas

**Zero ideas.**

Reason: L09's entire mechanism is "remove duplicate bytes." The codebooks are already global constants;
non-zero duplicate blocks are 0.0000% of a 2.1 GB sample; replicated scales are 2.56% of the shard but 0%
of the SSD read path; duplicate reads are 0.00%. The measured realisable byte reduction is therefore 0 MB/token
and the theoretical ceiling (+3.9% at best, +0.2% realistically) is an order of magnitude below the −61%
byte cut that 2x requires. Spending a lens slot on it would misdirect the kill-test and offline-proof stages.

Cheapest offline test that could resurrect L09 (not run here, data already exists): re-run
`47-cache-99-bound/evidence/dedup.c` over a fresh 2.1 GB sample of the 10.7 GB model file and histogram the
repacked slot images. Resurrection gate would need >5% non-zero duplicate blocks; 47 measured 0.0000%.

Confidence: **high** — the binding number (0.0000% non-zero dups) is MEASURED on a large sample, the codebook
location is verified in source, and the scale number is MEASURED with the SSD-path consequence explicitly checked.
