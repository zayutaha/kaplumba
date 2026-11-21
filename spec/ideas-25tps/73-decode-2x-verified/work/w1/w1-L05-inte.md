# L05 / integrator — sub-expert granularity (gate/up/down split, partial residency, per-matrix eviction)

**Bottom line: 0 idea records.** No mechanism in this lens multiplies with any other lens, and the two
forms of sub-expert granularity that are realizable are **already in the shipped stack or already
measured dead**. My integrator-specific contributions: (§1) the full combination matrix, showing every
L05×other pair is 0 or negative; (§2) the exact shipped-stack mechanisms that preempt L05; (§3) proof
that the domination bound survives the frame's page-cache factor f and SSD rate R, so no combination
can rescue it. The phys/cont/lite reports reach 0 by dominance; I reach 0 by combination structure.

## 1. Which pairs multiply? (integrator question 1) — none (DERIVED)

The calibrated frame is `wall_cycle = G + B·(1−f)/R`, G = 32.73 ms/cycle, R = 4.84 GB/s, f = 0.30
(FACTS.md:131-133). L05 changes none of {G, B, f, R, τ} when the three projections are co-consumed
(`MoE.cpp:160-169`, `moe_expert_slab.h:89-91`; FACTS.md:68), so its direct term is 0. The only
indirect term is h (a share of G hidden under reads). Pair-by-pair:

| Pair | Interaction | Verdict |
|---|---|---|
| L05 × L01/L02 (replacement, arena MB) | Split slots cover no more whole experts at equal bytes (`w1-L05-phys.md:16-23`); moving MB into the arena is L02's gain, not L05's | **0** (additive at best; L05 contributes 0) |
| L05 × L31 (read size / merge) | Both directions measured dead: `PACKED_MERGE=1` −27% at 10.7 GB (69 notes:328-338) and −35% sampled (`merge-seq-ab.md:5-10`); `DEMAND_PIECE_BYTES` flat (`demand-pieces-ab.md:42-45`), `SPEC_PIECE_BYTES` −5/−7% (`w0-F8e-c.md:173-174`) | **negative** |
| L05 × L18/L20/L22 (overlap = h) | The only realizable L05 form is "gate/up before down so gate/up computes while down is in flight". It touches h alone | **0 in the combo that matters**: frame's best stack already sets h=1 (`FACTS.md:138-143`), so L05's h contribution is subsumed; measured overlap-vs-full = 11.330 vs 11.331 tok/s (~0%, `splash-overlap-expert-wait/implementation_notes.md:50-52`) |
| L05 × L12/L14 (cache-aware q, width) | τ can change, but bytes/cycle `B = MB/token × τ`; a split cannot reduce MB/token (§3), so τ gains are L12/L14's alone | **0** |
| L05 × Belady/perfect replacement | Belady@2362 = 74.2% (FACTS.md:36-38); gate+up-only split needs ≥87.9% break-even (`w1-L05-phys.md:41-48`), achievable nowhere on the cache curve (`README.md:22-25`, ~84% at +2.3 GB) | **negative** |

The frame's own multiplication arithmetic closes it: full overlap (h=1) + full SSD rate (6.69) −12.4%
wasted bytes = **23.1 tok/s, still short of 24.4** (FACTS.md:142). That combination already assumes
h=1; L05 cannot add to it. Even if L05 could deliver h=1 from h=0, h=1 alone is only **14.7 tok/s**
(FACTS.md:138), a +2.5 tok/s ceiling that is absorbed by the best-case stack, not multiplied with it.

## 2. What the shipped stack already does that blocks L05 (integrator question 2)

Both realizable directions of sub-expert granularity are pre-empted, each by a different shipped flag:

```text
read side   gate/up/down have per-projection offsets in one packed file
            (ExpertStore.hpp:888-890 regions[z][i]; PackedMerge.hpp:44-48; splash-chat:29)
            -> PACKED_MERGE = OFF (unset, PackedMerge.hpp:11-17; splash-chat absent),
               so 3 separate reads today. Turning ON (the ANTI-L05 direction, fewer reads)
               is measured dead 3x. Splitting further is measured dead too. L05's
               "per-matrix eviction" reintroduces more reads on top of that.

compute side SPLASH_EXPERT_EXECUTION=overlap is ON (splash-chat:26; ExpertExecution.hpp:42-43).
            ExpertStore.cpp:4093-4117: hostDeferred(load) + addRoutedResident(gate/up)
            + lookahead down/combine, then resume -- i.e. resident gate/up already
            computes during the read window, and REUSE_DOWN=1 (splash-chat:39,
            ExpertLookahead.hpp:147-155) already avoids recomputing down.
            -> "stream sub-matrix, compute as it lands" is built and on, and was
               measured ~0% vs full.

cache side  residency is ONE binary bit per whole expert: SlotRecycler + one slot table
            (ExpertStore.hpp:9-17, 879-898; moe_expert_slab.h:89-91; D10 kill,
            SIXTY_LOG.md:95-101). There is no per-projection resident field to set.
```

So building L05 would mean *undoing* two shipped mechanisms (binary slot residency; merged-layout
read planning) to reintroduce a granularity whose cache value is 0 and whose compute value is already
collected. That is the structural block, independent of the byte algebra.

## 3. The dominance bound survives combination (DERIVED)

Let f be the uniform page-cache fraction and R the SSD rate. For any split resident set with cost ≤ B,
full hits ≤ whole-expert hits (`w1-L05-phys.md:16-23`). Miss bytes for a split are
`B_miss^split = Σ_i p_i(1−h_i^split) s_i ≥ Σ_i p_i(1−h_i^whole) s_i = B_miss^whole`, and the frame
applies the SAME factor `(1−f)/R` to both because f is a per-byte page-cache average (FACTS.md:87-88)
and the three projections are contiguous in the packed file (PackedMerge.hpp:44-48). Hence
`wall_cycle^split − wall_cycle^whole = (1−f)/R · (B_miss^split − B_miss^whole) ≥ 0` for every
(f, R): **no choice of f or R can make the split win**. The same factoring kills the apparent
"gate+up in arena, down served by page cache" hybrid: the (1−f) factor cancels from the 87.9%
break-even exactly, leaving it above Belady@2362 (74.2%). This is the integrator-level reason no
pair multiplies: L05's only variable (which bytes are resident) has a coefficient that is identical
in every other lens's frame.

## 4. Dead-list check (FACTS.md:38-39; WORKER-RULES 7)

- **D10 — cache per projection (down-only)**: KILL, decisive byte arithmetic — down-only reads ≥57%
  of expert bytes vs 25% whole-LRU / 12% whole-Belady → 2.3–4.6× more reads; no per-projection
  residency field exists (`SIXTY_LOG.md:95-101`; FACTS.md:114-115). No changed condition: the new
  10.7 GB numbers (52% hit, 2,046,400 B/expert, 472.6 MB/token; FACTS.md:14,68-70) make a split
  worse at equal bytes.
- **PACKED_MERGE**: KILL, MEASURED at target config (69 notes:328-338: 11.95/11.52 < control
  12.09–12.34; merge-seq-ab.md:5-10: 13.50→8.72 tok/s, MB/tok 277→317). Its opposite (piece split)
  is also killed (demand-pieces-ab.md:42-45; w0-F8e-c.md:173-174). Both directions of read-side
  granularity are closed at 10.7 GB — no "changed condition" exists.
- **overlap**: measured ~0% vs full and headroom ≤3–5 ms/cycle <5% gate
  (`splash-overlap-expert-wait/implementation_notes.md:50-58`; `w1-L20-arch.md:13`).

## 5. Cheapest offline test (confirm the zero; no model)

Replay `69…/t3/oracle/routes.jsonl` at equal arena bytes: (A) whole-expert slot 2,046,400 B with a
single LRFU stack; (B) gate+up 1,211,200 B / down 835,200 B with three independent stacks. Report
full-hit count and miss bytes; predicted B hits ≤ A and B bytes ≥ A at every f (§3). To prove the
replay can discriminate, sabotage by making down free to cache — the sign must flip. This is a KILL
confirmation, not a value proof; no idea survives it. I did not promote it to a record because the
byte difference cannot exceed 0 (§3).

## IDEA RECORDS: 0

Reason: no L05 pair multiplies — its direct frame term is 0 and its only indirect term (h) is already
at h=1 in the stack that comes closest to 24.4 (§1); the shipped stack already runs the split-compute
overlap + REUSE_DOWN and the anti-split packed-read layout (§2); and the dominance bound is invariant
to f and R (§3), so no partner in another lens can rescue it. Both read-side directions are measured
dead at the target config (§4). Confidence: **high** — combination algebra on calibrated FACTS
numbers, three independent primary A/B kills, and source lines for every shipped mechanism.
