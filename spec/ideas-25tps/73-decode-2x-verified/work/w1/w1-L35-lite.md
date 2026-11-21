# w1-L35-lite — L35 literature: exact MoE offloading (2023–2026)

Read-only: no model, no build, no edit outside this file. Paper mechanisms are recalled from knowledge (the stance forbids web); **no paper's claimed speedup is used in gain arithmetic** — every number below comes from `FACTS.md` with `path:line`, or is labelled DERIVED/GUESS.

## Headline verdict

**0 idea records.** The named offloading engines have no exact mechanism that is both (a) new to this repo and (b) not already bounded below 24.4 tok/s. They collapse into three families, all of which the sibling lenses and the dead list have already priced:

| family | papers in my assignment | owner here | status |
|---|---|---|---|
| predictive prefetch / proactive caching | MoE-Infinity, ProMoE, ExpertFlow, MoE-Lightning, DAOP, Fiddler, EdgeMoE, PowerInfer-2 | `w1-L21-lite.md:9-28` (L21), `w1-L20-lite.md:37-48` (L20) | shipped depth-1 lookahead + read-ahead; deeper/wider prediction dead (`FACTS.md:114`, `72…/tasks.md:30-33`) |
| fine-grained / block-level residency | fMoE, Klotski, PowerInfer-2 (clusters) | `w1-L05-lite.md:12-28` (L05), `w1-L06-lite.md:12-15` (L06) | dense gate/up/down consumed together → byte-dominance proof, zero bound |
| compute/IO overlap | Fiddler, LLM-in-a-flash (compute-on-arrival), PowerInfer-2 | `w1-L20-lite.md:41-44`, `w1-L34-lite.md:72-98` | ceiling h=1 → 14.7 tok/s, h=1+R6.69 → 20.3, both < 24.4 (`FACTS.md:138-139`) |
| co-activation layout (a 4th, placement-only family) | LLM-in-a-flash row/column bundling, EdgeMoE expert graph, MoE-Infinity affinity | `w1-L30-lite.md:6-41` (L30) | byte-neutral variant is a no-op; byte-increasing variant fails the ≥98.4% co-read gate (MEASURED 76.86%) |

## Survey — each named work, checked against this repo

| Work / method (from memory; no full text on disk) | Exact as used for offload? | Status at 10.7 GB here, with source |
|---|---|---|
| **MoE-Infinity** (VLDB'24) — gate-signature predictor + expert cache for offloaded training, segment parallelism | yes if all experts kept | training, not decode; our arena + EARLY_AHEAD is the end state (`FACTS.md:10`, `w1-L21-lite.md:11`, `w1-L06-lite.md:15`). Training segment-parallel is batching — single-user non-goal (`spec.md:28`) |
| **ProMoE** (ATC'25) — proactive next-layer caching, cross-request preloading | yes (prefetch only) | 1-layer lookahead already ships (`FACTS.md:80`); depth>1 = −8% live, +11 MB/token (`w1-L21-lite.md:17`); idle-turn prefetch killed (`README.md:14`) |
| **Fiddler** (ATC'24) — CPU/GPU orchestration, prefetch + compute arriving experts on CPU | yes | CPU experts dead (P15/P16, `SIXTY_SHORTLIST.md:124`); host-stage wait +5 pt hit → tok/s flat (72 D30, `FACTS.md:26`, `72…/tasks.md:30-33`). Overlap ≈0 measured (`w1-L20-lite.md:42`) |
| **ExpertFlow** (2024) — expert-activation prediction + token routing for comm/compute co-scheduling | yes (prefetch only) | co-activation kept as +0.6 pt only; predictors dead (`w1-L21-lite.md:14`, `w0-F8a-a.md:100`) |
| **fMoE** (SC'24) — multi-granularity fine-grained expert blocks, unequal sub-block reuse | yes if weights unchanged | precondition fails: gate/up/down share one slot and one fused pass, all three planes consumed per use (`w1-L05-lite.md:29-33`); per-projection cache D10 killed (`SIXTY_SHORTLIST.md:123`) |
| **DAOP** (data-aware offloading/prefetching, 2024) | yes (placement/prefetch) | data-feature predictor = the killed predictor family (`w0-F8e-a.md:5`: cold-score 24.3% recall, +1.84 GB unused prefetch); no distinct mechanism remains |
| **Klotski** (2024/25) — block-level rearrangement to remove arena fragmentation | yes | fragmentation ≈0: 7 size classes already whole-expert-sized, 16 KiB alignment = 0.0224% of arena (`w1-L06-lite.md:13`); shared pool 53.0% > per-block 48.2% (`FACTS.md:93`) |
| **MoE-Lightning** (PPoPP'24) — profile activation patterns, prefetch into expert buffer, pipeline | yes | = arena + read-ahead + depth-1 lookahead, already shipped (`FACTS.md:10,80`; `w1-L20-lite.md:39`) |
| **EdgeMoE** (2023) — per-expert compressed weights, metadata-based expert estimate / early exit | **no** (per-expert bitwidth is a quant change; early exit skips) | forbidden by `spec.md:28-30`; the *exact* half (hot experts resident, stream rest) is the shipped arena + page-cache L2 (`FACTS.md:10,88`) |
| **PowerInfer-2** (ATC/OSDI'24) — neuron-cluster streaming from flash, compute while loading, activation predictor | streaming exact; predictor exact only with demand fallback | within-expert sparsity absent here (`w1-L05-lite.md:33-34`); compute-on-arrival ≤3.2 ms/cycle, <5% gate (`w1-L20-lite.md:41`) |
| **LLM-in-a-flash** (Apple'23) — row/column bundling, windowing, demand paging with sparse predictor | bundling exact; windowing byte-increasing | co-activation 76.86% vs ≥98.4% economic gate, amplification 1.13–1.35× (MEASURED/DERIVED, `w1-L30-lite.md:16-18,25`); byte budget is a ÷2.56 cut (`FACTS.md:33`) |
| **FlashMoE** (2026), **SP-MoE / DraftExpert / MoE-SpAc / MoE-SpeQ / SpecMoEOff** (2025–26) | mostly yes as prefetch/admission; DraftExpert's trained expert is not allowed | abstract-level prior sweep: best = draft-lookahead admission, which is "draft-guided retention, oracle ceiling +3.5%, DEAD" (`26-haiku-idea-sweep/out/h4-literature.md:8-96`, `README.md:37`); FlashMoE's +51% claim conflicts with measured policies (`FACTS.md:94-95`) |

**No work in the assignment survives de-duplication.** This is not a judgement that the papers are wrong — it is that on this engine their mechanism is either already implemented, already measured dead, or its enabling premise (within-expert sparsity / large co-activation clusters / batch parallelism) is false at 10.7 GB.

## Frame check: why even a perfect version of the whole family is < 24.4

From the calibrated frame (`FACTS.md:128-149`, all DERIVED on its numbers): `wall_cycle = G + B(1−f)/R`, G = 32.73 ms/cycle, R = 4.84 GB/s, f = 0.301, B ≈ 971 MB/cycle (`FACTS.md:14-15,131-132`). Today 12.19 tok/s (`FACTS.md:12`). The best family-wide outcome is h=1 (perfect overlap) + R=6.69 (SSD ceiling, `72…/tasks.md:23-25`) + removal of all 12.4% unused prefetch = **23.1 tok/s** (`FACTS.md:142`) — still below 24.4. Reaching 24.4 additionally needs a page-cache fraction f≈0.45 at unchanged Cached Files, which the user forbids growing (`FACTS.md:144-147`, `spec.md:32`). No offloading paper changes the *set of expert bytes that must be applied*; they only move when bytes arrive, so none can cross this bound.

## Dead-list check (`FACTS.md:111-122`; `README.md:28-30`; `SIXTY_SHORTLIST.md:116-134`)

Closest kills, none invalidated by a changed condition:
- predictive prefetch 05, 09, 11, 14, 36, 38, 39, 46 + 72 D30 (`FACTS.md:114`, `FACTS.md:26`): 10.7 GB has a *smaller* arena than the kills, so prefetch bytes are more, not less, expensive.
- replacement / admission: LRFU, frequency, hot-pin, layer-aware, Hawkeye +0.5 pt, horizon-limited Belady = LRU (`FACTS.md:115`, `FACTS.md:90-95`); draft-guided retention oracle +3.5% DEAD (`README.md:37`).
- deeper lookahead chain, unconditional tree verify, free-rider branches, wavefront verify (`FACTS.md:116-117`).
- per-projection cache D10, byte-weighted eviction D09, persist hot set D27 (`SIXTY_SHORTLIST.md:123,126`; `FACTS.md:61-62`).
- page-cache double-copy / mlock / file-backed arena (`FACTS.md:118`, `spec.md:31-32`). No new measurement since any of these kills changes the result — nothing to re-propose.

## Exactness guard contributed by L35 (not a gain; worth recording)

A reference engine on disk warns that changing expert residency can change gather/reduction order and fork greedy output: "Cache capacity changes gather/reduction order, so greedy outputs can fork at marginal token choices" — 57/60 bit-identical at 25% residency in *that* engine (`reference/omlx/docs/MoE_Expert_Offload.md:122-133`, MEASURED there, not here). **This does not transfer to Splash**: the final combine walks route slots in fixed order `slot = 0..routes_per_row` and accumulates into a float (`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/metal/kernels/shared/moe.metal:451-476`); residency only changes which subset stages an expert, and each subset's experts are sorted by ID before staging (`…/runtime/model/ExpertStore.cpp:3571-3592`). Consequence: a cache-policy change does *not* fork tokens via reduction order here, so the sibling replacement/packing ideas are not disqualified by the oMLX observation. This is a de-risking note for L01/L02/L06, not a new gain source.

## Cheapest offline test (only if the coordinator wants an L35-specific audit)

None needed to reject: the rejection is a de-duplication against reports already on disk. If a named work is claimed as "not yet tried", the gate is: name its distinct mechanism, map it to one of the four families above, and show a measurement on `69…/t3/oracle/routes.jsonl` (`FACTS.md:101-103`) that contradicts the family's cited kill with numbers. Without that, treat as dead.

## Confidence

High on the zero verdict: each of the 14 works is mapped to an owner report or a cited kill; the family-wide ceiling (23.1 tok/s, `FACTS.md:142`) is below target; and the one guard I add is verified against engine source. Low only on DAOP's precise method (recalled from memory, no full text on disk) — but its mechanism is a predictor, and predictors are dead here regardless of its exact formulation.
