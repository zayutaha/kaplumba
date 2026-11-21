# L02 Memory reshuffle — stance: literature (w1-L02-lite)

## What I did differently from the other L02 helpers
w1-L02-arch / -phys / -inte already cover the *one* movable allocation (the 113–119 MB
SSD state-staging buffer, `QwenState.cpp:267`, FACTS.md:56-62), the prefill-scratch lend sink, and the
arithmetic bound. I do not repeat those. My job is the **literature question**: of the exact
memory-reshuffle / memory-tiering methods published for offloaded MoE and LLM inference (2023–2026),
is any (a) exact, (b) new here, and (c) able to move MB into the arena? Methods below are from model
knowledge only — no web access, and the only local reference checkout is `reference/omlx` (AGENTS.md §7),
which contains no MoE-offload reshuffle code. Specific paper performance numbers are therefore NOT
claimed; only method names and mechanism classes.

## Literature survey — memory-reshuffle methods, classified for THIS engine
| Method / source (from knowledge; no local copy) | Exact? | New here? | Verdict for L02 at 10.7 GB |
|---|---|---|---|
| **FlexGen** (2023) — offline search over GPU/CPU/disk placement under a memory budget; treats "how many bytes for weights vs KV vs activations" as an optimised variable | Exact (placement only) | Mechanism new (engine hardcodes `--expert-memory 4950M`) | The search has nothing to move: FACTS.md:61-62 says only 0.125 GB (quant, forbidden — spec.md:29) and 0.119 GB (feature loss) are movable; D04/D05/D06 recovered ~0 (72 `tasks.md:26-37`). A search formalises the null, adds no tok/s. |
| **LLM in a flash** (Apple, 2023) — "windowing" a few layers resident + "column balancing" of down-proj reads + "bundling" | Exact | No — windowing/caching already shipped as the shared arena + READ_CACHE page-cache L2 (FACTS.md:10, :87-88) | Streaming 3.62 GB dense weights from the existing page cache to free arena would add ~3.6 GB/cycle of reads: 0.142 ms/MB × 3600 ≈ 511 ms/cycle (FACTS.md:24) — killed by the speed model by three orders of magnitude. |
| **EdgeMoE** (2023) — store a compact low-bit "base" of every expert in fast memory, load a residual from flash | **Not exact** (lossy base) | — | Violates WORKER-RULES §4 / spec.md:29 (no quantisation or lossy change). Rejected on exactness before any arithmetic. |
| **Fiddler** (2023) — all experts in CPU DRAM, GPU as LRU cache + quantisation | Partly; quant part not exact | No — GPU-as-cache + 3-bit already ours or killed (72 tasks.md:12-13, SIXTY_SHORTLIST.md:116-119) | CPU-DRAM tier, not GPU-SSD; quant part forbidden. |
| **MoE-Infinity** (2023) — activation-history prefetch + hot/cold expert split + asynchronous CPU↔GPU swap | Exact (history-based, no skipping) | No — hot pins / layer-aware / history prefetch all dead (FACTS.md:113-115 ideas 09/11/14/38/46; README.md:8,13,15) | Hot-pin loses 7.5 pt in sim; D30 prefetch +5 pt hit, tok/s flat (72 tasks.md:30-33). |
| **Klotski** (2023) — memory planner partitions RAM between weights/KV/expert cache; FIFO+lookahead prefetch; recompute-based scheduling | Exact | No — planner's "small cache + parallel prefetch" is our 2362-slot pool; recompute has no big intermediates in decode (KV 0.109 GB int8, GDN state 0.276 GB fp32 — FACTS.md:57-58, both fixed) | Almost no recomputable activation to reclaim; the planner's optimum here is "leave as is". |
| **MoE-Lightning** (2024) — contiguous expert weight buffer, activation-statistics prefetch, overlap loading with compute | Exact | No — contiguous PACKED arena + lookahead + overlap already shipped (FACTS.md:10, :80) and SSD-overlap is the separate h lever (FACTS.md:146-147), not L02 | Already in the shipped stack. |
| **PowerInfer-2** (2024) — fine-grained expert *segments*, flash-resident cold parts, minimal segment staging buffer | Exact if split is by weight, not activation | This is sub-expert granularity = **L05**, not L02 (LENSES.md:44) | Poaches another lens; staging shrink (0.220 GB, FACTS.md:54) is D04/D06 territory and bound at ~0 recompute. |
| **vLLM / SGLang expert-offload** (2024–25) — CPU-offloaded experts with LRU/GPU cache + prefetch | Exact | No — same LRU/prefetch family, already shipped and killed in variants (FACTS.md:113-115) | Nothing new. |
| **"Persistent hot expert set across turns"** (MoE-Infinity lineage / SIXTY D27) | Exact | No — D27 KILLED (SIXTY_SHORTLIST.md:125) | Dead. |

## Result: ZERO new ideas from L02 + literature
Every exact memory-reshuffle method in the literature is either **already in the shipped stack**
(shared arena cache, page-cache L2, LRU-family replacement, lookahead/prefetch, packed contiguous
experts), **a non-exact quant/lossy trick forbidden by the rules** (EdgeMoE base+residual, lower-bit
drafter codebook), **a different lens** (PowerInfer-2 segments → L05; column balancing → L04/L31),
or **killed by measurement here** (hot pins, layer-aware eviction, persistent hot set, prefill lend
D23/D06, unused lanes D05, dynamic arena growth D22 — FACTS.md:113-122, 72 `tasks.md:17-37`,
SIXTY_SHORTLIST.md:106-110).

## Why this is the right answer, not a cop-out
1. **The ledger leaves almost nothing to reshuffle.** FACTS.md:50-62: arena 4.969 GB / 2362 slots,
   dense 3.62 GB fixed, drafter 0.523 GB fixed, staging 0.220 GB fixed-at-1-lane, KV 0.109 GB fixed;
   only 0.125 GB (quantisation change, blocked by spec.md:29) and 0.119 GB (feature loss, user-parked)
   are "movable". Total exact-and-allowed movable MB ≈ **0** at 10.7 GB.
2. **Even giving away everything cannot reach 2x.** Neighbour helpers derived the bound: generous
   case +0.27 tok/s (12.49), absolute case (every non-arena byte donated) ≈14.5 tok/s — both far below
   24.4 (FACTS.md:31-38 needs ≤185 MB/token). The literature methods cannot beat arithmetic.
3. **The one literature method that *would* create arena headroom is the user-refused rule-bend.**
   FlexGen/D22-style "grow the arena past 10.7 GB" is the only way memory reshuffle becomes a
   material lever, and it is exactly the waiver the user rejected twice (`SIXTY_SHORTLIST.md:106-110`,
   spec.md:32). If R7 needs the single rule-bend, that is it — not an idea I can propose as allowed.

## Dead-list check (explicit)
Closest dead items to any literature reshuffle idea: D22 dynamic arena (`SIXTY_SHORTLIST.md:106-110`),
D23 lend scratch (72 `tasks.md:17-19`, +0.39 inside spread), D04/D05/D06 (`tasks.md:26-37`),
D27 persist-hot-set and D26 4464 slots = the reverted 15 GB config (`SIXTY_SHORTLIST.md:125`),
page-cache double-copy / file-backed arena (FACTS.md:117-118). **No changed condition exists** that
would revive any of them at 10.7 GB: the arena is now closer to the capacity cliff, not further
(phys helper, 69 notes:143-145).

## Confidence
**High** that L02 + literature yields no new exact speed idea; the three other L02 stances independently
reach the same "lens exhausted" verdict from different angles.
