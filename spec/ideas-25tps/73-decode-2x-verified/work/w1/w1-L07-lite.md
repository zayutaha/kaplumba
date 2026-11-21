# L07 (cross-turn refill / carry-over / think-time prefetch) — stance: literature

Read: WORKER-RULES.md, LENSES.md, FACTS.md, spec.md, README.md (ideas-25tps), SIXTY_SHORTLIST.md,
72 tasks.md, W0 F8a/F8b kill reports, `26-haiku-idea-sweep/out/{h3,h4}*.md`, `reference/lean-qwenflash/README.md`.
No model loaded, no build, no edits outside this report. All numbers sourced/labelled.

## Literature map: cross-turn / idle-time methods for offloaded MoE (exactness + novelty here)

| paper / engine | method | exact? | new here? |
|---|---|---|---|
| **MoE-Infinity** (ATC'24) + **ExpertFlow** ('24) | persistent GPU "hot expert" cache across requests + activation-predictor prefetch, overlapped with compute | exact (prefetch is a hint) | hot-cache = our arena (FACTS:53-54) already persists across turns; predictor prefetch killed (05/09/11/38, F8a:11-17) |
| **Pre-gated MoE** (MICRO'23) + **SP-MoE** (arXiv 2510.10302) | compute gate ahead of the previous layer so experts are fetched before use | exact (gate is deterministic) | our 1-layer lookahead "reuse-down" already does this (FACTS:80); deeper depth measured slower (h4:69-76; F8b:32) |
| **ServerlessLLM** (OSDI'24) | during idle, preload the *predicted* next request's working set into GPU | exact | next turn's tokens are unknown during think time; arena holds ~1 cycle only (bound below) |
| **LLM-in-a-flash** (Apple'23) / **PowerInfer** (SOSP'23) / **EdgeMoE** ('23) / **FlashMoE** | persistent hot-neuron set + "reloading"/windowing + recency/frequency replacement | exact | hot-pin/frequency policy killed (R14 −7.5 pt, F8a:20; README:17,22); page-cache L2 already ships (FACTS:87-88) |
| **lean-qwenflash** + vLLM/SGLang prefix caching | save recurrent-state/KV checkpoints so multi-turn follow-ups decode immediately (TTFT) | exact | already in engine: SPLASH_IDLE_REPLAY, SSD prefix cache (h3:21-23; SIXTY P04/P13 installed); **TTFT-only, tg/s = 0 by construction** (h3:6-8,53; F8a:82) |
| **MoE-SpAc / DraftExpert / MoE-SpeQ / SpecMoEOff** (h4:8-23) | speculative draft used as prefetch/admission signal, or trained draft expert | exact for admission hint; trained expert NOT exact under our no-retrain rule | draft-lookahead admission (h4 idea 1) is lens B/L16, not cross-turn; trained draft expert = self-draft family, killed |

## Binding bound (why L07 cannot reach 24.4)

- Cross-turn can only change the arena's state at the *start* of a turn. Arena = 2362 slots; capacity cliff ≈2064 distinct pairs/cycle (FACTS:53,92). So it can warm at most ~1 decode cycle of experts.
- Demand bytes/cycle = 267.26e9/670 = **398.9 MB/cycle** (DERIVED from FACTS:13-15). Per turn = 344 tokens (1377/4), so a perfect one-cycle preload saves **1.16 MB/token = 0.25% of 472.6** (DERIVED).
- Speed model (FACTS:20,128-131): Δwall = 0.142·1.16 = 0.165 ms ⇒ **12.19 → ~12.21 tok/s, +0.02** (DERIVED). Even a *perfect* cross-turn refill is ~0.2% of the target gap.
- Independent of the 24.4 target: perfect replacement itself only reaches ≈19.7 tok/s (FACTS:36-38). Cross-turn is a special case of replacement, so it inherits that ceiling.

**MEASURED check that kills the premise** (my read-only script on `…/t3/oracle/routes.jsonl`, kNoSlot=4294967295;
turn gaps at cycles 152/308/436 with 3.05–4.06 s think-time pauses; segment boundaries confirmed by 592-cycle trace):

```
turn seg 0-151:   overall hit 0.418  first10 0.455
turn seg 152-307: overall hit 0.406  first10 0.466
turn seg 308-435: overall hit 0.476  first10 0.580
turn seg 436-591: overall hit 0.421  first10 0.420
pooled first10-of-turn = 0.480   vs   overall = 0.428
```

i.e. the arena is **already warm at turn starts** (hits *higher* than steady state — the prior turn's tail and the
re-prefilled context reuse the same experts). The "cold arena after think time" premise is refuted: there is no
cold-start dip for idle refill to fix. (Trace's overall 42.8% is its own logging config, not BASE's 52.0%; the
*direction* — no start-of-turn penalty — is the point.)

---

### IDEA 1 — Idle-time pre-gated refill of the known conversation prefix
- lens / stance: L07 / literature (ServerlessLLM idle working-set preload + Pre-gated MoE + lean-qwenflash:39 cross-turn carry-over).
- mechanism: In the 3–5 s think gap, run the router/drafter over the *known* context tokens (system prompt + all prior turns, which the next turn re-prefills) to get their expert set, and pin those experts into the 2362-slot arena, evicting cold entries. No engine math changes; the hint only decides which bytes are resident before the next request.
- exact because: prefill recomputes all router decisions on the real prompt; residency affects only which bytes are read, never the matvec or sampling. Greedy tokens and the sampling distribution are unchanged by construction.
- memory delta: 0 MB (same arena, different victim choice). Total stays 10.7 GB.
- gain arithmetic: cap = warm one cycle = 399 MB/turn = 1.16 MB/token → 12.19→~12.21 tok/s, **+0.02** (DERIVED, above). Real gain < this because the next prompt is unknown and the arena is already warm (MEASURED hit 0.48 at turn starts > 0.428 overall).
- dead-list check: closest = R14 idle-turn-prefetch (hot pins lose 7.5 pt, F8a:20) and 26-h3 cross-turn exact prefix restore (SKIP: "tg/s gain = 0 by construction", F8a:82). No changed condition that invalidates the kill: same arena size, same single-user chat, and the new MEASURED data shows *more**, not less, warmth at turn starts. Prefetch predictors (05/09/11/38) also killed. → **KILL on arrival.**
- cheapest offline test: already done here — pooled turn-start hit (0.480) vs overall (0.428) on routes.jsonl; script above. A negative continues to kill it; do not fund an engine change.
- confidence: **high (that it is dead)** — literature method is exact but its one benefit (cold-start) does not exist in our traces and its byte ceiling is +0.02 tok/s.

### IDEA 2 — Think-time page-cache warming of next-turn experts
- lens / stance: L07 / literature (LLM-in-a-flash "reloading" + shipped READ_CACHE page-cache-as-L2, FACTS:87-88).
- mechanism: during think time, `read()` the experts of the known context into the OS page cache so next turn's demand reads are served from RAM, raising the page-cache-served fraction f (BASE f=0.301, FACTS:128-131) without decode-time SSD bytes.
- exact because: reads are hints; no math or token change.
- memory delta: grows **Cached Files**, which is explicitly forbidden (spec.md:32, rule 5; user declined twice) — total footprint rule breached, not a movable delta. → blocked by rule, independent of gain.
- gain arithmetic: if f rose 0.301→0.40 the frame model credits ~part of the "serve more from page cache" lever (FACTS:146-147), but the routed experts of the next prompt cannot be known during think time, and the arena cap means only ~1 cycle of them matter (1.16 MB/token ceiling → <+0.05 tok/s, DERIVED). D07 victim cache (Cached Files overlap) also killed (SIXTY D07; 72 T10 queued to kill).
- dead-list check: 72 D07 (victim cache mincore) + F8 page-cache double-copy kill; spec.md:32 outright prohibition. No changed condition. → **KILL (rule violation + dead).**
- cheapest offline test: none needed — forbidden by spec before any measurement.
- confidence: **high (blocked)**.

## Verdict for the coordinator
L07 has **no exact path to 24.4**. Every literature cross-turn method is either (a) already shipped (prefix/state carry-over = TTFT-only), (b) on the dead list (hot pins, predictor prefetch, deeper lookahead, victim cache), or (c) bounded by a 2362-slot arena that can warm ~1 cycle ≈ +0.02 tok/s, with the supposed cold-start benefit refuted by MEASURED hit rates. Do not promote either record to kill-test/implementation. The 2x gap sits in decode-time bytes/overlap (FACTS §Frame), not between turns.
