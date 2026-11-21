# w1-L09-arch — L09 duplicate bytes across experts, stance = archaeologist

Read mode; no files touched except this report. All cited numbers are MEASURED facts (FACTS.md or a
`path:line` spot-check) or explicitly labelled DERIVED/GUESS arithmetic on them.

**Verdict: 0 idea records.** The archaeology found every L09-shaped mechanism in `wt-59-t4i` is
either already on and doing its job, already measured and killed, or lossy and therefore forbidden.
The one genuinely half-built byte replication (IQ3_S scale replica in the repacked arena) is worth
≤+0.18 tok/s and has no flag to turn off. No changed condition justifies re-proposal.

## 1. Archaeology inventory — what the source actually contains, and what it would do at 10.7 GB

| mechanism | state in `wt-59-t4i` / shipped config | what it is, in bytes | disposition at 10.7 GB |
|---|---|---|---|
| `SPLASH_EXPERT_PACKED` | **ON** — `splash-chat:30`; reader `ExpertStore.cpp:303-307,1144-1164` | Packed file stores each expert's 3 projections once, 16 KiB-aligned; builder copies GGUF bytes verbatim, **no dedup** (`rebuild_packed_experts.py:48-55`). `experts.bin` = 51,153,717,248 B (`ls -l`, MEASURED) | Already on; it is a layout, not a dedup lever. Nothing to turn on. |
| `SPLASH_PACKED_MERGE` | **OFF (unset)**; `PackedMerge.hpp:11-21`, read at `ExpertStore.cpp:1752-1753` | Merges one expert's gate/up/down into one `preadv`; `planPackedReads` at `PackedMerge.hpp:64-82` | KILL: ABAB×2 11.95/11.52 vs control 12.09–12.34 (`w0-F8c-a.md:55`; `69/implementation_notes.md:330-339`), and −27%/−35% in two other live tests (`w0-F8b-c.md:23`, `w0-F8e-c.md:175`). Not cross-expert dedup; leave off. |
| `SPLASH_SPEC_PIECE_BYTES`, `SPLASH_DEMAND_PIECE_BYTES` | **OFF (default 0 = one piece)**; `ExpertStore.cpp:1762-1770`, `PackedMerge.hpp:23-42` | Read splitting only | No byte duplication involved; no L09 content. |
| Repacked IQ3_S scale nibble | **HALF-BUILT by design — no flag**; `gguf_repack.metal:195-207` writes `scale << 26` into each of the 4 uint words of a 32-element group | Native GGUF stores one 4-bit scale per group (`QuantFormat.h:157`, 110 B/block); repack stores **4 copies/group** = 1.5 B redundant/group. This is the only "duplicate bytes stored many times" in the arena. | 0% on the SSD read path (`70/SHORTLIST.md:200-204`); arena-only gain ≤+0.18 tok/s (§2). Already killed as "IQ3_S scale de-duplication" (`w0-F8c-a.md:81`). |
| IQ grid/codebook tables | **ALREADY stored once** — `QuantTables.h:9-20`, `kIQ3SGrid[512]`, `kIQ4NLValues[16]`, etc. (also :96,:130,:196,:326,:584,:842) | `QUANT_CONSTANT ... constexpr`, one table per format in the kernel binary, not per-expert blobs | No per-expert copy exists to remove. Already optimal. |
| Drafter selector codebooks | **Tuned at 15 GB, not deployed** — `draft/model.bin`, 2 × 127,139,840 B BF16 (`w0-F3-a.md:15`; `DFlashDraft.cpp:449-457`). af4g64 fake-quant saves ~190 MB (`splash-memory-trim-r9/implementation_notes.md:60-67`), int8 saves −125 MB | Codebook compression = lossy (af4 predecessor RMSE 0.0756 on RMS 0.83, ~9%; `r9 notes:66`) | Forbidden: spec.md:15-16,28-29 require no format/quality change. int8 path also killed (`w0-F8a-c.md:45`). Do not deploy. |
| `SPLASH_EXPERT_READ_CACHE=1` + SELECTIVE_CACHE unbounded | **ON** — `splash-chat:33-34`; FACTS.md:87-88 | The same expert byte is resident twice: arena (4.969 GB) + OS page cache (Cached Files 3.7–3.9 GB, FACTS.md:17). This is the binary's *only* real duplication, and it is temporal (same expert), not cross-expert. Worth +1.72 tok/s, f = 0.301 | Keep ON. It is not L09; its own live census is D07 (`w0-F8c-b.md:55` / `SIXTY_SHORTLIST.md:83-85`). A content-hash dedup store would re-key it and destroy the L2. |
| Arena capacity knobs (slot margin 8, prefetch limit 10, ahead readers 6) | **ON / tuned for the current config** — `splash-chat:31,37-38`; `RuntimeArenas.hpp:104-107` | Decide slot count (2362) and read scheduling, not duplicate bytes | Duplicate *ratio* is a property of the weights, not the arena size; at 2362 vs 4464 slots the same ~0 duplicates hold. No L09 content. |

## 2. The one half-built item, priced (why even it is below the keep bar)

Path: `gguf_repack.metal:195-207`; format `QuantFormat.h:157`; shapes FACTS.md:66-69. Labels DERIVED.

- Redundant scale per 32-element group = 4 copies × 4 bits − 1 copy × 4 bits = **12 bit = 1.5 B** (DERIVED).
- One IQ3_S projection = 640 rows × 80 groups/row = 51,200 groups → 51,200 × 1.5 B = **76.8 KB** redundant (DERIVED); gate+up = **153.6 KB/expert** in an IQ3_S layer.
- Only 9 of 48 layers use IQ3_S gate/up (`w0-F5-b.md:17`, MEASURED). With the shared pool's 2362 slots spread over 48 layers (slot-to-layer split NOT measured → **GUESS**), ~443 slots sit in IQ3_S layers → ~66 MB of replicated scale bytes. Upper end if all 2362 slots could be IQ3_S: 363 MB; the measured whole-shard scale fraction (2.56%, `70/SHORTLIST.md:201`) applied to the 4.969 GB arena gives 127 MB (matches `w1-L09-phys.md:38`).
- 66–127 MB / 2.006 MB per slot = **+33 to +63 slots = +1.4–2.7% capacity** (DERIVED).
- Cache curve 53.0% @2362 → 74.2% @4464 (FACTS.md:91) gives ≈33.3 pt/ln(slots); Δhit ≈ +0.46 to +0.87 pt (**GUESS**, curve-shape assumption).
- reads/token 409 × 0.480 → 409 × (0.480−0.0046..0.0087) = −1.9 to −3.6 reads × 2.405 MB = −4.5 to −8.7 MB/token → ×0.142 ms/MB (FACTS.md:24) = +0.64 to +1.24 ms/token → **+0.09 to +0.18 tok/s** (DERIVED/GUESS).

+0.18 tok/s max is inside the BASE cross-run spread ±0.2–1.0 (FACTS.md:12) and far below the
+12.21 tok/s needed. It also requires editing *both* the repack kernel and the MoE matvec word
format (the scale is replicated because each 32-bit word is consumed independently), so it is a
two-kernel change for sub-noise gain. The 70 kill already covers it: 2.56% of shard, 16→12 B
bit-infeasible, 0% of SSD reads (`w0-F8c-a.md:81`; `70/SHORTLIST.md:200-204`).

## 3. Why the overall lens cannot contribute (bound, from FACTS only)

Target 24.4 tok/s = 41.0 ms/token vs 81.85 today (FACTS.md:32,14); at 0.142 ms/MB that is a
−287.7 MB/token byte cut, i.e. 472.6 → 184.9 (FACTS.md:33). Every duplicate class measured here
is either already stored once (codebooks), 0.0000% non-zero (byte blocks, `47-cache-99-bound/spec.md:22-23`
via `w0-F8b-a.md:18`), 0.00% (duplicate reads, `w0-F8b-a.md:6`), or 0% on the SSD path (scales,
`70/SHORTLIST.md:204`). Granting the physically impossible case that all duplicate bytes were on
the read path and removable: ≤4.36% of 472.6 = 20.6 MB/token → 79.0 ms → **12.66 tok/s**, only
7.2% of the required byte cut (DERIVED; same bound as `w1-L09-cont.md:35` and `w1-L09-phys.md:24`).
Realisable Δbytes/token = 0 → Δtok/s = 0.

## 4. Dead-list check (WORKER-RULES §7)

Read: `spec/ideas-25tps/README.md`, `67-decode-2x/`, `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`,
`72-sixteen-live-tests/tasks.md` (via the F8 digests), `FACTS.md:111-122`, and all `w0-F8*` reports.

Closest kills, with the specific condition:
- **47 byte dedup / lossless compression of experts** — KILL, 0.0000% non-zero dups, zstd −19 3.9%, xz 3.5% (`w0-F8b-a.md:18`; `47/spec.md:22-23`).
- **70 IQ3_S scale de-duplication (Xdecode-04)** — KILL, 2.56% shard, 0% SSD, 16→12 B bit-infeasible (`w0-F8c-a.md:81`; `70/SHORTLIST.md:198-205`).
- **69/70 `SPLASH_PACKED_MERGE`** — KILL, ABAB slower and −27%/−35% (`w0-F8c-a.md:55`; `w0-F8e-c.md:175`).
- **70 duplicate-expert interning / lossless slot compression / blob interning** — PARTIAL only, conditional on duplicates existing or entropy ratio <0.75; 47's 0 duplicates and ~7.83 bits/byte fail both conditions (`w0-F8c-b.md:55,63`; `64-radical-prefill-tests/x1-report.md:5,7`).
- **41 h2 duplicate expert reads / 70 within-cycle read dedupe** — KILL, 0 MB/token (`w0-F8b-a.md:6`; `w0-F8c-c.md:67`).
- **43/34 drafter codebook int8 / af4g64** — KILL or forbidden: −79/−125 MB, tg/s −1.5% (noise), lossy (`w0-F8a-c.md:45`; `w0-F8b-a.md:7`).

**Changed condition since the kills: none for L09.** Same weights, same GGUF formats, same repack
kernel, same content-hash-free read path, same box. The arena is smaller (2362 vs 4464 slots), but
duplicate ratio is a property of the weights, not of capacity; the only second-order effect (a saved
byte is a slightly more valuable slot) is priced in §2 at ≤+0.18 tok/s. No re-proposal is justified.

## 5. Ideas

**Zero.** Reason: archaeology finds no half-built, flag-gated-off, or 15 GB-tuned mechanism in
`wt-59-t4i` that removes duplicate expert bytes from the SSD read path. The one half-built
replication (IQ3_S scale in the repacked arena) is arena-only, ≤+0.18 tok/s, needs a two-kernel
change, and is already killed; codebooks and the shared expert are already stored once; the only
real duplication is the temporal page-cache L2, which is shipped ON, worth +1.72 tok/s, and must
stay. Budgets for kill-tests/offline proof should go to byte-cut and overlap levers, not L09.

Cheapest offline test if a resurrection is demanded (no model load, no build, <20 min): re-run
`47-cache-99-bound/evidence/dedup.c` over all 51.15 GB of routed experts (FACTS.md:70) and histogram
64 KB blocks; additionally hash the *repacked* IQ3_S plane0 to confirm the 4× scale replica count
(`gguf_repack.metal:200-205`). Resurrection gate should require >5% non-zero duplicates on the read
path; 47 measured 0.0000%. Sabotage: inject one duplicated block and confirm the counter jumps.

**Confidence: high** — the binding numbers are MEASURED (47: 0.0000%; 70: 2.56%/0% SSD; PACKED_MERGE
live ABABs all negative), the flag states are read from the shipped config and source, and the
≤+0.18 tok/s ceiling uses the coordinator-calibrated 0.142 ms/MB model (FACTS.md:128-145). The only
uncertainty (slot-to-layer distribution, hence 66 vs 127 MB) cannot affect the verdict: even the
high end is sub-noise.
