# L05 / archaeologist — sub-expert granularity (gate/up/down split, partial residency, per-matrix eviction)

**IDEA RECORDS: 0.** My two L05 siblings (phys, lite) already proved the byte/hit bound is zero; my job was to check
whether the *engine source* hides a half-built or flag-gated sub-expert mechanism that changes that verdict at
10.7 GB. It does not: every sub-expert mechanism in `wt-59-t4i` is either (a) a **compute-side** partition that is
already shipped ON and saves 0 SSD bytes, (b) a **flag-gated-off read-split** that was live-tested and killed
(−27…−35% tok/s), or (c) a **whole-expert** structure that is structural, not a toggle. I give the census so the
zero is auditable, plus two things the other reports did not cover: the capacity-cliff argument that closes the
"partial hit" escape hatch, and the overlap/frame consistency check.

All paths below are in `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/` unless stated.

## 1. Archaeology census — every sub-expert/projection mechanism in the shipped tree

| mechanism (code) | gate / default | shipped @10.7 GB? | what it would do here | verdict |
|---|---|---|---|---|
| `MoeTileExecution{All,Resident,Missing}` + `SubsetBase+s` (`metal/abi/MoE.h:76-95`) | compile-time enum, no env | **yes**, via `SPLASH_EXPERT_EXECUTION=overlap` | partitions gate/up and down kernels by *which tiles are resident*. Compute-only; reads remain whole-expert. | BUILT & ON; not a cache lever |
| `SPLASH_EXPERT_EXECUTION=full\|serial\|overlap` (`model/ExpertExecution.hpp:36-53`, default `FullAfterLoad`); `ExpertStore.cpp:4092-4131` | opt-in env; default `full` | **overlap** (`splash-chat:26`) | `hostDeferred` computes resident gate/up while missing experts read (`ExpertStore.cpp:4093-4100`; `ops/MoE.cpp:657-663`), then down once over all tiles (`MoE.cpp:524-525`). | half-built overlap, ON, Δbytes=0 |
| `SPLASH_LOOKAHEAD_REUSE_DOWN` (`model/ExpertLookahead.hpp:147-155`; `MoE.cpp:524-525`; `ExpertStore.cpp:4106`) | default on; `=0` disables | **1** (`splash-chat:39`) | reuses the down projection the provisional resident-only chain already computed; exact pass runs down on *missing* tiles only. Saves GPU work on already-resident weights. | compute-side, ON, Δbytes=0 |
| `SPLASH_LOOKAHEAD_PARTIAL` / `_DEPTH` (1..6, default 1) / `_DEEP_LIMIT` (8) / `_DEEP_INFLIGHT` (16) / `_CHAIN` (router\|full) / `_CHAIN_MOE` / `_ROWS` (`model/ExpertLookahead.hpp:3-135`) | default depth 1; deeper knobs off | `PARTIAL=1`, `REUSE_DOWN=1`, no depth override (`splash-chat:39`) | deeper chain = resident-only MoE on skipped layers to feed read-ahead. Prefetch-only; +5 pt hit gave no tok/s (72 D30, `FACTS.md:114`), deeper chain on dead list. | half-built, deeper form DEAD |
| `Impl::Size` per-layout arena `regions[3][3]`; `MoeExpertLoadProjection{planes[3],slot_bytes[3]}`, `params.projections[3]` (`ExpertStore.cpp:882-898`; `metal/abi/MoE.h:209-231`) | structural, no flag | yes | the **load** kernel can write each projection to its own fixed plane; 3 regions already exist. But plane bases are fixed per pool — a design audit records that per-slot variable offsets would need new kernel descriptors (`w0-F8e-c.log:2925`). | enables per-projection *load*, NOT per-projection *eviction* |
| `GlobalSlotPool` keyed `ExpertKey{layout,block,expert}`, one `resident`/lease per slot (`model/GlobalSlotPool.hpp:30-57,98-135,249-258`) | structural, no flag | yes (metadata model) | residency is **whole-expert by construction**; one kResidentBit per slot (`metal/abi/MoE.h:76`). Splitting requires new key + kernel bit. | structural; matches D10 kill (`SIXTY_LOG.md:97`) |
| `SPLASH_PACKED_MERGE` = off\|1\|spec (`model/PackedMerge.hpp:11-21`; `ExpertStore.cpp:1752-1753,1828-1829`) | **default Off**, unset in `splash-chat` | **no** | fuses an expert's 3 projection reads into one `preadv`. Flag-gated OFF and LIVE-KILLED: single run 13.09 looked good, ABAB×2 11.95/11.52 < control 12.09–12.34 (`w0-F8c-c.md:41`; `w0-F8e-c.md:175`, −35%/−27%). | DEAD (MEASURED); do not revive |
| `SPLASH_SPEC_PIECE_BYTES` / `_DEMAND_PIECE_BYTES` (`ExpertStore.cpp:1762-1770`; `PackedMerge.hpp:23-42`) | default 0 = one piece | no | split a projection read into ≤n-byte pieces. Exact but measured null/negative (`w1-L13-arch.md:7`; `demand-pieces-ab.md:43-46`). | DEAD (MEASURED) |
| `SPLASH_EXPERT_ISOLATE_BLOCKS` / `_STREAM_ALL_BLOCKS` / `SPLASH_ARENA_LEGACY` / `_WARMUP` (`model/ExpertBlockPolicy.hpp:32-64`) | off/diagnostic | `ISOLATE_BLOCKS=0` (`splash-chat:28`) | per-block isolated arenas. At 2362 slots shared beats isolated 53.0 vs 48.2% (`FACTS.md:93`; `w0-F8c-c.md:35`). | off correctly; not a sub-expert lever |
| `SPLASH_MOE_RESIDENT_ERROR_*` / `ops/MoeResidentError.hpp` | diagnostic, off | no | traces the error of a resident-only output. Its product (resident-only pass that skips reads) is the non-exact self-draft phase-2 kill (`FACTS.md:122`). | cannot be made exact |

**Archaeologist conclusion:** the only sub-expert machinery in the tree is on the *compute* side
(`ResidentSplit` + `REUSE_DOWN`), and it is already shipped ON. It cannot change bytes/token, which is the only
quantity the byte model charges for (`FACTS.md:128-134`). The cache itself is whole-expert by construction, and
the one flag that ever touched per-projection reads was measured and killed twice.

## 2. Addition to the dominance proof: partial hits do not escape via the capacity cliff

Phys/lite count only *full* hits (all three pieces present). A lurking objection is that a split could still save
bytes on *partial* hits — e.g. gate+up resident, down evicted → read only down (835,200 B instead of
2,046,400 B, piece sizes `w0-F5-b.md:15`, `w1-L05-phys.md:32-34`). That escape is closed by the cliff:

- FACTS.md:92 (MEASURED sim): "Capacity cliff at ~2064 distinct pairs per cycle (1945 slots → 10.7%)." Each
  independent pool must hold ≳2064 pieces or its hit rate collapses toward ~10%.
- Two pools therefore need ≳4128 pieces just to stay on the plateau, but the whole arena holds only 2362 slots
  (`FACTS.md:53`). With B/2 each, the gate+up pool holds ≈2369 MiB / 1.2112 MiB ≈ **1956 pieces** (DERIVED) —
  i.e. *below* the cliff, ≈10–20% hit; the down pool ≈2369/0.8352 ≈ 2836 pieces can be ~55–60%.
- Expected bytes/route ≈ 0.85·1.2112 + 0.42·0.8352 ≈ **1.38 MB** vs whole-expert miss 0.48·2.0464 ≈
  **0.98 MB** (DERIVED from `FACTS.md:14,68-70` and the piece sizes). Unequal splits are worse: giving gate+up
  85% of B leaves the down pool ≈850 pieces (≈5% hit) → ≈1.22 MB/route. No split reaches 0.98 MB.
- This matches the phys report's 87.9% gate+up break-even (`w1-L05-phys.md:41-48`), which exceeds
  Belady@2362 = 74.2% (`FACTS.md:36-38`). **Confidence: high** — the cliff is the reason, not just arithmetic.

## 3. Frame consistency check (why I do NOT propose "credit the shipped overlap" as an idea)

The calibration (`FACTS.md:130-134`) fits `wall_cycle = G + B·(1−f)/R` with **G = 32.73 ms/cycle** and states
"Overlap o ≈ 0 today", yet `SPLASH_EXPERT_EXECUTION=overlap` is shipped ON. These are reconcilable: G is a *fitted*
constant, so it already absorbs whatever the resident-gate/up window hides. Re-labelling part of G as `h` would be
double-counting, not a new lever. To gain, one would have to move *additional* fixed work into the deferred window,
which needs more resident gate/up — i.e. a bigger/better cache, exactly what L01/L02 own and what Belady@2362 caps
at ≈19.7 tok/s anyway (`FACTS.md:36-38`). The shipped `SPLASH_EXPERT_SERVICE_TIMING`
(`model/ExpertServiceTiming.hpp:12-16`) could measure the true hidden ms if someone wants the number, but that
needs a live GPU-timer run — not offline, and not a gain source. Flag for the coordinator only.

## 4. Dead-list check (WORKER-RULES §7)

- **D10 — Cache per projection (down only)**, KILL: down-only reads ≥57% of expert bytes vs 25% whole-LRU /
  12% whole-Belady → 2.3–4.6× MORE reads (`70-sixteen-at-10gb/ideas/SIXTY_LOG.md:95-101`; `w0-F8d-a.md:14`).
  Changed condition since kill? **None.** The 10.7 GB numbers (52% hit, 2,046,400 B/expert, `FACTS.md:14,68-70`)
  make splits *worse*, not better.
- `SPLASH_PACKED_MERGE`, KILL (MEASURED, −27…−35%): `w0-F8e-c.md:175`, `w0-F8c-c.md:41`, `w0-F8b-b.md:26`.
- `SPLASH_DEMAND_PIECE_BYTES`/`SPEC_PIECE_BYTES`, null/negative: `w1-L13-arch.md:7`.
- Per-layer slots (28), PARTIAL +2.2% est < +5% gate (`w0-F8a-a.md:49`); shared beats isolated
  (`w0-F8c-c.md:35`). D09 byte-weighted eviction +1.07 pt < gate (`w0-F8d-a.md:13`).
- No new measurement invalidates any kill; re-proposal would violate `FACTS.md:38-39`.

## 5. Cheapest offline test (only if the coordinator distrusts §2)

Replay `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers × 8 rows × 11 routes, `FACTS.md:100-103`) twice at
equal arena bytes: (A) whole-expert slot cost 2,046,400 B with LRFU; (B) two pools, gate+up 1,211,200 B and down
835,200 B, each with its own LRFU, counting **partial**-hit bytes as well as full hits. §2 predicts (B) ≥ (A) in
bytes/token because the gate+up pool lands below the ~2064-piece cliff. Sabotage: make down free to cache (cost 0)
and confirm (B)'s byte curve flips below (A) — that proves the script discriminates on the cliff, not just on a
constant. No model load, no build. Expected verdict: KILL (as in `w1-L05-phys.md:70-77`).

## IDEA RECORDS: 0

Reason: the only sub-expert mechanisms in the engine are compute-side partitions that are already shipped ON and
save zero SSD bytes; every cache/read-side sub-expert variant is structurally whole-expert, dominated at fixed
memory (§2, with the cliff closing the partial-hit escape), or already live-killed (§4). No exact path from this
lens changes MB/token, so tok/s stays 12.19 (`FACTS.md:14`) and the full 12.21 tok/s gap to 24.4 remains.
Confidence: **high** — algebraic domination + the measured cliff + two independent live kills, agreeing with
`w1-L05-phys.md` and `w1-L05-lite.md`.
