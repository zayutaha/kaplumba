# w1-L09-cont — L09 duplicate bytes across experts, stance = contrarian

Verdict: **0 ideas.** I attack the frame rather than propose a mechanism. L09 does not merely
"find no duplicates" — its three necessary conditions are each independently false, and the one
real duplication in this binary is *temporal*, not cross-expert, so a cross-expert dedup scheme
would be net-negative (it would break the page-cache L2 that already pays +1.72 tok/s).

All arithmetic DERIVED from FACTS.md numbers; labels explicit.

## 1. What must be true for L09 to contribute to 24.4

From FACTS.md:14,32,24: today 81.85 ms/token, target 41.0 (-40.85), marginal cost 0.142 ms/MB.
Required byte cut = 40.85/0.142 = **287.7 MB/token**, i.e. 472.6 -> 184.9, **÷2.56**
(matches FACTS.md:33). Three conditions are jointly necessary:

- **C1 — on the SSD read path.** The calibrated speed model is `wall_cycle = G + B(1-f)/R`
  (FACTS.md:131), where B is *bytes read*. Bytes removed only from the arena image, only from the
  on-disk shard behind a cacheable fd, or only from RAM replication do not enter B.
- **C2 — removable without a forbidden change.** spec.md:15-16,28-29 forbids any format/quality
  change. GGUF already stores one scale per group and global codebooks, so "shared once" is already
  true at the format level; creating new sharing would require weight tying (see §2, K3).
- **C3 — large.** The duplicate pool must be ≥60.9% of 472.6 MB/token. The largest byte-waste
  number anywhere in FACTS is unused prefetch at 12.4% (FACTS.md:13), worth only 12.19 -> 13.2
  tok/s when fully removed (FACTS.md:141). L09's own ceiling (§2) is ≤4.36% of bytes.

## 2. Which FACTS / source number makes each condition false

| condition | killing number | source |
|---|---|---|
| C1 | IQ3_S scale replication is 2.56% of the shard but **0% of SSD reads** — GGUF already stores one scale nibble/group | `70-sixteen-at-10gb/ideas/SHORTLIST.md:198-205` (MEASURED); `wt-59-t4i/runtime/metal/abi/QuantFormat.h:10,157` |
| C1 | byte dedup over a 2.1 GB sample: **0.0000% non-zero duplicates**; 64 KB blocks: 0 dups; only all-zero padding 1.5-1.8% (not on the GGUF read path) | `47-cache-99-bound/spec.md:22-23` (MEASURED) |
| C1 | best reversible field-split codec c = 1.0091x (0.90%); grid/code entropy 7.68-7.93 bits/byte, whole shard ~7.83 | `64-radical-prefill-tests/x1-report.md:5,7` (MEASURED/DERIVED) |
| C2 | all IQ codebooks are `QUANT_CONSTANT ... constexpr` tables in the kernel binary, not per-expert blobs: `kIQ4NLValues[16]`, `kIQ3SGrid[512]`, `kIQ3XXSGrid[256]`, `kIQ2XXSGrid[256]`, `kIQ2XSGrid[512]`, `kIQ2SGrid[1024]`, `kIQ1SGrid[2048]`, `kFP4Values[16]` | `wt-59-t4i/runtime/metal/abi/QuantTables.h:9-20,96,130,196,326,584,842` (CODE) |
| C2 | the meta plane holds a *data-dependent* fp16 `d` per block (`QuantFormat.h:138-147,150-197`, e.g. IQ3_S `meta_bytes=2`, IQ2_S `meta_bytes=2`, Q2_0 `meta_bytes=2`); two experts share a scale only if their weights were tied, which changes dequantized values -> violates exactness (spec.md:16,28) | `wt-59-t4i/runtime/metal/abi/QuantFormat.h:150-197` (CODE + logical consequence) |
| C3 | impossible best case, granting every duplicate in §2 were on-SSD and removable: 1.8% padding + 2.56% scales = 4.36% of 472.6 = 20.6 MB/token; 14.76 + 0.142x452.0 = 79.0 ms -> **12.66 tok/s**. That is 20.6/287.7 = **7.2% of the required byte cut** and +0.47 of the required +12.21 tok/s. Realisable value = **0** because C1 fails for every class. | DERIVED from FACTS.md:13,14,24,33 + 47/SHORTLIST numbers above |

**K3 — the self-contradiction.** L09 asks to "store shared bytes once." The only bytes that
*differ* between experts and are small enough to plausibly share are the meta-plane scales. They
are data-dependent. Making them equal across experts is weight tying, not dedup: it changes the
dequantized weight and therefore greedy tokens and the sampling distribution. So under spec.md:16
the lens has no legal mechanism left — codebooks are already global, identical blocks do not
exist, and scales cannot be made to match.

## 3. The angle everyone missed — the duplication is cross-*tier*, not cross-expert

The binary's one genuine duplication is the same expert resident twice: once in the 4.969 GB
arena (FACTS.md:53) and once in the OS page cache (Cached Files 3.7-3.9 GB with flags on,
FACTS.md:17). That is the mechanism behind f = 0.301 and the +1.72 tok/s of READ_CACHE
(FACTS.md:87-88,131). It is **D07**, queued at `72-sixteen-live-tests/tasks.md:50` (SURVIVES-
NEEDS-LIVE, ceiling ~+0.6 tok/s GUESS, KILL if arena∩page-cache overlap <300 MB —
`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:70-75`).

The contrarian point the other L09 reports stop short of: a cross-expert dedup store is not just
worthless here, it is **negative expected value**. It re-keys expert bytes by content hash rather
than GGUF file offset; READ_CACHE's cacheable fd is keyed by those offsets (FACTS.md:87-88), so it
would destroy the L2 — the one mechanism that lowers the effective marginal cost from 0.2068 to
0.142 ms/MB (FACTS.md:20-24) — to recover ≤1.8% of bytes. Trading a measured +1.72 tok/s lever
for a ≤1.8% byte cut (~+0.2 tok/s) is a net loss of order −1.5 tok/s (DERIVED from FACTS.md:88
and the §2 ceiling arithmetic). The spec already forbids growing Cached Files (spec.md:31-32),
so there is no way to compensate.

Conclusion for the coordinator: **close L09 as a mechanism family, and do not close the D07
twin-copy census on L09's evidence.** D07 is a different (temporal, same-expert) mechanism with
its own live gate; L09's 0.0000% measurement says nothing about it.

## 4. Dead-list check (WORKER-RULES §7)

Closest kill: **"47 byte dedup / lossless compression of experts"** — KILL, 0.0000% non-zero dups,
zstd -19 3.9%, xz -9e 3.5%, ~7.83 bits/byte (`47-cache-99-bound/spec.md:22-23`;
`work/w0/w0-F8b-a.md:18`). Second: **"IQ3_S scale de-duplication (Xdecode-04)"** — KILL, 2.56%
whole shard, 0% SSD, 16->12 B bit-infeasible (`70/SHORTLIST.md:198-205`; `w0-F8c-a.md:81`).
Third: **within-cycle read dedupe** — KILL, 0.00% real duplicates (`w0-F8c-a.md:74`). Also checked:
`ideas-25tps/README.md:28` (zstd, KQuant), `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`,
`72-sixteen-live-tests/tasks.md`, `FACTS.md:111-122`.

**Changed condition since the kills: none.** Same weights, same GGUF formats, same repack kernel,
same cacheable-fd read path, same box. The arena is smaller (2362 vs 4464 slots) but duplicate
ratio is a property of the weights, not of cache size; the only second-order effect (a saved byte
is a slightly more valuable slot) is priced in §2 at +0.2 tok/s, inside the BASE spread of
±0.2-1.0 (FACTS.md:12). No re-proposal is justified.

## 5. Ideas

**Zero.** Reason: C1 fails for every byte class (codebooks are kernel constants; non-zero
duplicate blocks are 0.0000%; scale replication is RAM-only/0% SSD; padding is not on the GGUF
read path), C2 fails for the only remaining class (scales are data-dependent -> tying breaks
exactness), and C3 fails by 7.2% even in the physically impossible all-duplicates-on-SSD case.
The lens's maximum contribution is +0.47 tok/s against a required +12.21, and its honest
realisable contribution is 0, with a plausible −1.5 tok/s if implemented naively because it
breaks the cacheable-fd L2 (§3). Funding a kill-test or offline-proof stage for L09 would waste
that budget; the correct disposition is "closed, already measured," with D07 tracked separately.

**Cheapest offline test if anyone insists on resurrection:** re-run
`47-cache-99-bound/evidence/dedup.c` over all 51.15 GB of routed experts (FACTS.md:70), not the
2.1 GB sample, and histogram 64 KB blocks. Resurrection gate should require >5% non-zero
duplicates; 47 measured 0.0000%. Sabotage: inject one duplicated block and confirm the counter
jumps.

**Confidence: high** — the binding numbers are MEASURED (47: 0.0000%; 70: 2.56%/0% SSD), the
codebook location is verified in source, and the link from B to tok/s is the coordinator-calibrated
model (FACTS.md:128-145). The one uncertain quantity (D07's sign) is explicitly outside L09.
