# w1-L20-lite — L20 (cross-layer pipelining), stance: literature

Read in full: WORKER-RULES, LENSES, FACTS, spec.md, README, F8a/b/c/d/e reports, the
`w1-L17-lite.md` sibling, `ExpertLookahead.hpp`, `Qwen4ExpTarget.cpp:700-757`, and the
`splash-deep-lookahead-default` spec/plan/tasks. Read-only: no model, no build, no edits outside this file.

## 1. What "cross-layer pipelining" already is in this engine

The lens asks for starting layer l+1's reads or dense work before layer l's experts finish. That mechanism
is **already shipped and already at its exactness boundary**:

- Depth-1 `SPLASH_LOOKAHEAD_PARTIAL=1` + `REUSE_DOWN=1` are on in splash-chat (F1-c:19; FACTS.md:10,80).
  While layer L's experts load, the GPU carries L's *resident-only partial output* through L+1's front
  half/router; the routes it picks drive L+1's read-ahead (ExpertLookahead.hpp:3-8; F6-b:22,27;
  Qwen4ExpTarget.cpp:648-656,704-743).
- It is **prefetch-only by construction**: "the exact pass rewrites every buffer the provisional dispatches
  write before it reads it" (ExpertLookahead.hpp:5-8; Qwen4ExpTarget.cpp:704-710). So greedy tokens and the
  sampling distribution cannot change — this is the one exact form of cross-layer pipelining.
- The lookahead dispatches live in the *same* `CommandGraph` (`step.graph`, Qwen4ExpTarget.cpp:720,724,741),
  i.e. they already execute in the expert-wait window rather than after it.
- Deeper chains are implemented (`SPLASH_LOOKAHEAD_DEPTH` 1..6, `CHAIN`, `DEEP_INFLIGHT`,
  ExpertLookahead.hpp:17-36,63-101) and **measured dead**: depth sweep @15GB d1 13.37, d2 12.25,
  d3 10.95, d4 9.81, d6 8.15 tok/s, MB/token 254→288 (`splash-deep-lookahead-default/tasks.md:6`);
  depth-2 via resident-only MoE −8% / +11 MB/token (w0-F8b-a.md:14; w0-F8c-b.md:18). Each extra depth
  costs ~1.2 tok/s and +8–10 MB/token (`splash-deep-lookahead-default/implementation_notes.md:9`).

**Exactness wall (the reason this lens is exhausted):** router(l+1) is a function of layer l's *exact*
MoE output, which exists only after l's SSD reads land. Any "start l+1 compute before l finishes" that
uses l+1's result for output must therefore either (a) wait (no overlap), or (b) use an approximate
residual/route — which changes tokens. Only prefetch survives exactness, and prefetch costs bytes; the
byte cost of extra depth exceeds its τ gain, which is why the sweep above is monotonic down.

## 2. Literature → here (stance deliverable)

Named methods, each checked against on-disk evidence. "Exact?" assumes adoption as specified.

| Paper / engine (method) | Exact? | Status here for L20 |
|---|---|---|
| **MoE-Lightning** (PPoPP'24), **Klotski** (2024) — layer-wise expert pipeline / pre-scheduled fetch | yes (prefetch) | This *is* our depth-1 lookahead (§1). Multi-batch variant forbidden (single-user, spec.md:29). Deeper layer pipeline = depth>1, measured −8% and monotonic slower (w0-F8b-a.md:14; deep-lookahead tasks.md:6). Dead: "deeper lookahead chain" (FACTS.md:115). |
| **Pre-gated MoE** (2024) — cheap gate predicts expert IDs ahead of the real router | only as prefetch | Identical to shipped resident-partial-output lookahead (FACTS.md:80). Token-table/shadow-routing prediction and D30 hit +5 pt / tok/s flat all KILLED (FACTS.md:114; README.md:8,13). |
| **PowerInfer-2** (OSDI'24), **LLM-in-a-flash** (Apple'23) — compute-on-arrival; windowing + row/column bundling | bundling yes; windowing over routed MoE no | Compute-on-arrival = 60 Idea 3 / overlap family: ≤3.2 ms (~2.7%) and ≤~2 ms, below the 5% gate (w0-F8e-b.md:34; w0-F8e-a.md:38-39). Bundling needs co-routing the traces do not show (w1-L17-lite.md:38). |
| **Fiddler** (ASPLOS'23) — CPU/GPU orchestration, GPU advances while CPU computes arriving experts | yes if fixed-order combine | Compute overlap, not read overlap; belongs to L28. Shipped overlap ≈0% extra (11.330 vs 11.331 tok/s, w0-F8e-a.md:38). Does not create a new cross-layer read pipeline. |
| **ExpertFlow / EdgeMoE / MoE-Infinity / DAOP** (2023-24) — activation-aware prefetch/admission | yes (cache policy) | Prefetch family dead (FACTS.md:114; D30 FACTS.md:26). These cut bytes; they do not change the l→l+1 dependency. |
| **SP-MoE / DraftExpert / MoE-SpAc**, **FlashMoE / MoE-SpeQ** (2025-26) — draft-stage expert prefetch, ML policy | only as prefetch | Already assessed as "overlaps our lookahead; depth >1 slower; expected gain ~0" (`26-haiku-idea-sweep/out/h4-literature.md:69-92`; w1-L17-lite.md:40-41). Not new. |

**Literature bottom line:** every exact cross-layer method reduces to (i) depth-1 prefetch (shipped),
(ii) deeper prefetch (dead, slower), or (iii) compute-on-arrival / CPU offload (other lenses, <5% headroom).
No named method supplies a new exact way to start l+1 before l finishes.

## 3. Bound on this lens (why L20 alone cannot 2x)

From FACTS.md:131-145 (calibrated speed model, DERIVED arithmetic on its numbers):
`wall_cycle = G + B·(1−f)/R`, G = 32.73 ms/cycle fixed, R = 4.84 GB/s, f = 0.301, B ≈ 971 MB/cycle.
Today o ≈ 0 — the fixed work does **not** overlap reads (FACTS.md:131-134; w0-M1-c.md:27 fitted o = 0.05).
- Perfect hiding of all fixed work (h=1) → **14.7 tok/s**, i.e. +2.5 tok/s (+20.6%) over 12.19.
- h=1 + SSD at 6.69 GB/s → 20.3; + −12.4% wasted bytes → 23.1 (FACTS.md:138-142).
- Realisable h is smaller still: MoE compute (~16.7 ms of the @15GB kernel ledger, FACTS.md:42-44),
  repack (2.59 ms) and lm_head (inside dense GGUF 15.22 ms) all depend on expert data and cannot be hoisted;
  much of the hoistable front-half is *already* in the shipped lookahead. Measured GPU-side overlap headroom
  is 2.7–4.2% (<5% gate, w0-F8e-a.md:38-40); monolithic/one-command-buffer work gave ≈1.5 ms/cycle (~1%),
  B no gain, 5.73 ms estimate withdrawn (w0-F8b-a.md:39; w0-F8c-b.md:21).

So even an ideal L20 outcome lands near 14–15 tok/s, not 24.4. Reaching 24.4 needs the byte cuts + SSD-rate
levers (FACTS.md:144-147), which are other lenses; L20 can only be a small stackable add-on if any.

## 4. Ideas: ZERO new

No idea record survives, for concrete reasons:

1. **The exactness wall (§1)** forbids the literature's deeper pipelines: producing output from l+1 requires
   l's exact MoE output. The only allowed overlap is prefetch, and every prefetch-depth increase is measured
   slower with more bytes (deep-lookahead tasks.md:6; w0-F8b-a.md:14). No changed condition invalidates these
   kills — the 10.7 GB config has a *smaller* arena and the same causal dependency, so the byte penalty can
   only be worse, not better.
2. **The one untested L20 variant** — move the depth-1 lookahead to a second Metal command queue / issue it
   before the exact layer's barrier (proposed but not done as `splash-deep-lookahead-default/plan.md:10`
   candidate (b); T6 never measured GPU ms/step, `tasks.md:7`) — is **not claimed**, because the lookahead
   already runs inside the wait window (§1; F6-b:22), "provisional lookahead in wait window" is KILLED as
   "= current 1-layer lookahead" (w0-F8a-c.md:32; w0-F8a-b.md:41), GPU-side headroom is <5%
   (w0-F8e-a.md:38), and it would duplicate L17/L22 ownership (w1-L17-lite.md:64-68). It can be re-opened
   only if a read-only source audit finds a real barrier between lookahead submission and the demand wait.
3. **Host-side read-plan / finalize→submit overlap** (60 Idea 3 / Idea 4; 3–5 ms/cycle GUESS and 2.28 ms,
   w0-F8b-a.md:37-38; 60 ideas.md:98-112) is cross-layer in spirit but belongs to L27/L22 and is already
   owned by the sibling physicist report — not re-proposed here.
4. Every other candidate is on the dead list with a number: long-context/attention overlap ≤1.2%
   (w0-F8a-c.md:31); early spec submit −0.5% (w0-F8a-c.md:51); per-expert arrival gating ≤3.2 ms
   (w0-F8e-b.md:34); cross-cycle shadow reads / side arena +30% ceiling needs ≥50% of a 66 ms wait plus
   150–250 MB side arena (w0-F8c-b.md:59); 41 h1 late-read rescue ceiling 1.8% (w0-F8b-a.md:5).

## 5. Dead-list check (WORKER-RULES §7)

Closest kills: "deeper lookahead chain" (FACTS.md:115, w0-F8a-c.md:53, README.md:28) — no changed condition;
the 10.7 GB config weakens it. "2-layer-ahead expert prefetch" 57 T4 ~10% slower (w0-F8b-a.md:35).
"monolithic decode graph / one command buffer" ~1% and withdrawn estimate (w0-F8b-a.md:39).
"provisional lookahead = current 1-layer" (w0-F8a-c.md:32). All still hold; none is re-proposed.

## Confidence

High on the zero-idea verdict: it is the intersection of (a) the exactness dependency (router(l+1) = f(MoE(l)),
ExpertLookahead.hpp:5-8), (b) measured depth sweeps going monotonically down (deep-lookahead tasks.md:6),
(c) the consolidated dead list with numbers (FACTS.md:114-120; w0-F8e-a/b), and (d) two prior literature sweeps
that rejected the same papers (`26-haiku-idea-sweep/out/h4-literature.md:69-92`; w1-L17-lite.md §2).
The only uncertainty is that no 10.7 GB per-bucket GPU ledger exists (FACTS.md:48), so the realisable-h
slice cannot be measured here — but that fact can only shrink L20 further, never add an idea.
