# L40 / contrarian — "shipped flags that hurt at the smaller arena"

## FRAME VERDICT (attack first)

The lens premise — that flags tuned at 15 GB actively hurt at 10.7 GB — is quantitatively defeated by FACTS. The only *measured* harm of the shipped read-ahead/lookahead stack is **80.78 GB unused prefetch = 12.4% of all reads** (FACTS:13). The calibrated frame model prices eliminating **all** of it at 12.19 → 13.2 tok/s (FACTS:141): **+1.0 tok/s**, i.e. 8% of the +12.2 tok/s required. In time terms it removes 0.124×971×0.699/4.84/2.055 = **8.5 ms/token of the 40.9 ms/token that must be cut** (DERIVED). Even bolted onto h=1 and R=6.69 from other lenses, killing the 12.4% reaches only **23.1 tok/s** (FACTS:142) — still short of 24.4. **L40 alone cannot be the path; it is a ~1 tok/s supporting lever at best.**

For L40 to matter at all, the flags' harm must be mostly *arena churn* (speculative inserts evicting demand entries and depressing the 52.0% hit rate, FACTS:14), not raw bytes — because churn multiplies with replacement/capacity levers. The make-or-break number is FACTS:92: at 2362 slots the distinct-pairs cliff is ~2064/cycle. routes.jsonl can decide this offline.

The "lookahead reuse" half of the premise is **false**: `SPLASH_LOOKAHEAD_REUSE_DOWN` reuses a down projection the provisional pass already computed (`ExpertLookahead.hpp:147-155`); disabling it adds recompute, it does not save work. The shipped depth-1 setting is already the measured best (depth>1: +11 MB/token, −8%, dead — F8a-b:30), and AHEAD_READERS=8 was −4.6% (F8a-b:31). No flag here is a known 15 GB mis-tuning.

**Missed angle (everyone has the sign backwards):** at 10.7 GB read-ahead may be what keeps the engine viable, not what hurts it. READ_CACHE routes prefetch through a cacheable fd, so ~30% of bytes are page-cache-served (f=0.301) inside 3.7–3.9 GB of Cached Files (FACTS:17,88), and overlap o≈0 during the 33 ms fixed work (FACTS:133) leaves an idle SSD gap. D30 removed a flag (READ_CACHE) and got hit +5 pt but **tok/s flat** (FACTS:25). So "tune the flags down" is the wrong direction; the real interaction is that the page-cache L2 makes speculative bytes nearly free, which is exactly why removing them buys ~0.

---

### IDEA 1 — Census the 12.4% before believing it costs anything

- lens / stance: L40 / contrarian.
- mechanism: Use the shipped `SPLASH_EXPERT_SLOT_TRACE` (`read_start`/`read_finish` events, `ExpertStore.cpp:100`) plus routes.jsonl to classify every prefetch read as (a) physical-SSD vs page-cache-served (f=0.301), and (b) issued during demand-wait vs the fixed-work window (o≈0). Recompute physical bytes/cycle and SSD busy %. FACTS:148-149 explicitly says SSD busy % at 10.7 GB is NOT measured and names this exact trace. If the 12.4% unused prefetch is mostly page-cache hits or in the idle gap, its physical cost is ~0 and the whole "flags hurt at smaller arena" frame dies without touching the engine.
- exact because: instrumentation-only; no dispatch, no route, no buffer, no sampling change.
- memory delta: 0 MB (log buffer written to disk only).
- gain arithmetic: DERIVED bound — if all 12.4% is physical and in demand-wait, FACTS:141 gives +1.0 tok/s (12.19→13.2); if mostly cache/idle-gap, **+0 tok/s**. No upward surprise is possible beyond the same +1.0 bound.
- dead-list check: not a re-proposal — it is the measurement FACTS demands. Closest is D19 (SSD ceiling 6.69 < 6.875 gate, 72 tasks:23-25), but that measured peak throughput, not busy %/overlap at 10.7 GB.
- cheapest offline test: parse slot trace + routes.jsonl; histogram read_start phase vs cache-served fraction; no model load, no build.
- confidence: **high** — it either kills the lens cheaply or prices it; both end the argument.

### IDEA 2 — Arena-pressure-gated prefetch cap (the only non-dead "read-ahead hurts" variant)

- lens / stance: L40 / contrarian — accept the premise only at the one changed condition that actually exists.
- mechanism: Replace the fixed `PREFETCH_LIMIT=10` (`ExpertStore.cpp:2146,2254,2394,3517`) and EARLY_AHEAD admission with a cap derived from free arena slots above the demand working set: skip a speculative insert when its expert is already resident or when the victim is a demand entry. Changed condition: the arena is 2362 slots/4738 MiB (splash-chat config) with a ~2064 distinct-pairs/cycle cliff (FACTS:92); the 15 GB config had 4464 slots, where the same fixed cap never pressured capacity.
- exact because: prefetch changes only residency *timing*; the exact pass rewrites every provisional buffer (`ExpertLookahead.hpp:6-8`) and reads the union of verified rows regardless. Greedy tokens and the sampling distribution are unchanged.
- memory delta: **0 MB** — same arena, same staging; at most fewer transient prefetch buffers.
- gain arithmetic: DERIVED hard byte bound **+1.0 tok/s** (FACTS:141). Churn upside: FACTS:14 hit 52.0%; +1 hit pt ≈ 4.09 fewer reads/token ≈ 9.8 MB/token ≈ 0.30 ms/token at the BASE-effective 0.142 ms/MB (FACTS:24); reaching 24.4 would need ~40 pt — impossible. So even a perfect churn fix is a supporting lever, not the main path.
- dead-list check: 09 margin-aware-overprefetch (+20% bytes, 0 tok/s — F8a-a:13), 38 precise-prefetch scorer (−3.2% — F8a-b:63), D30 (hit +5 pt, tok/s flat — FACTS:25). Changed condition: all were at 15 GB / older configs with 4464 slots; none tested a slot-pressure cap against the 2362-slot cliff (F8a-a:110: all 01–40 numbers are pre-10.7 GB and un-remeasured).
- cheapest offline test: replay routes.jsonl with a LRFU 2362-slot arena; A/B fixed prefetch-10 vs pressure-gated; report demand hit %, reads/token, MB/token. Sabotage (AGENTS §3): force the gate to admit over-capacity and confirm demand hit % drops, else the coverage claim is void.
- confidence: **low-med** — byte bound is +1 tok/s; churn upside is unmeasured and the predictor family that would target it is 0-for-N on the dead list.

**Recommendation to coordinator:** spend one cheap offline job on Idea 1 first. It is the only way to tell whether this lens has even its +1 tok/s, and it needs no model, no build, and no engine change.
