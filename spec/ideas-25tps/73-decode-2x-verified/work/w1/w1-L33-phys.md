# w1-L33-phys — lens L33 (equation-level frame), stance physicist

Read mode; no file but this report touched. All constants are FACTS.md (commit 2ef948fa) with `path:line`; all arithmetic below is labelled DERIVED/GUESS and was computed with `python3 model/frame.py` (pure math, no model load). Frame: G=32.7255 ms/cycle, R=4.84 GB/s (ceiling 6.69), f=0.301, τ=2.055, x=472.6 MB/tok, B=971 MB/cyc (`model/frame.py:6`, FACTS:12,20-21,131-133); BASE 12.19 tok/s measured, 11.88 modelled. Target 24.4 tok/s = 41.0 ms/token (FACTS:32) = 84.2 ms/cycle (DERIVED).

## The three hard bounds (physicist's contribution)

**Bound 1 — SSD-bandwidth ceiling, independent of τ and G.** In the io-bound regime `tps = 1000·R/(x·(1−f))`; τ cancels exactly (DERIVED from `frame.py:11-14`). Numbers: today's bytes → **14.65 tok/s @ R4.84**, **20.25 @ R6.69**; at the Belady byte floor x=253.8 → **27.28 @ R4.84** (io-only). This is why "hide all fixed time (h=1)" alone stalls at 14.65 (FACTS:138): the io term, not G, is the wall.

**Bound 2 — byte/information floor.** At 2362 slots Belady is optimal at 74.2% hit → x ≥ 253.8 MB/tok (FACTS:36,91). No policy — realisable *or* oracle — can read fewer bytes/token at this arena and read granularity. With G attached: 19.0 tok/s @ R4.84,h=0; 23.56 @ R6.69,h=0; **37.71 @ R6.69,h=1** (DERIVED via frame; oracle ceiling).

**Bound 3 — Amdahl floor on G.** G=32.73 ms/cycle = 15.9 ms/token (DERIVED: G/τ) is irreducible without changing kernels/host. Even infinite SSD bandwidth caps speedup at 81.85/15.9 = 5.15×, but R is physically capped at 6.69 (< the 6.875 gate, FACTS:86,121), so the Amdahl speedup from R alone is 1/(0.195+0.805/1.38) = **1.285× → 15.7 tok/s** (DERIVED).

**Reachable set.** Oracle ceiling = 37.71 (Belady bytes + h1 + R6.69). Generous *realisable* ceiling = **23.12 tok/s** (every physically-achievable lever stacked: x=414 after removing all unused prefetch, h=1, R6.69, f=0.301; FACTS:142; GUESS that all 12.4% wasted prefetch bytes are removable with no hit loss). The target 24.4 sits in the 23.12–37.71 gap. From the `frame.py` x_needed grid: (h1,R6.69,f0.301) needs x≤392 = hit ≥60.1% (today 52.0%); (h1,R6.69,f0.45) needs x≤499 — the **only corner where today's 472.6 already fits**. Every corner that clears 24.4 requires h=1 AND R=6.69; f=0.45 (forbidden, spec.md:32) is the only way to do it at today's bytes. Best realisable hit gain ever seen here is Hawkeye +0.5 pt (FACTS:115) — 8.1 pt needed is ~16× that. **Verdict: 24.4 is not reachable by any demonstrated realisable mechanism at 10.7 GB.**

---

### IDEA 1 — Gate GO on one offline-measured scalar: realisable hit ≥60.1% at 2362 slots

- lens / stance: L33 / physicist (upper bound → minimum sufficient condition).
- mechanism: Convert the byte budget into a single hit-rate target the whole plan can be tested against. Logical routed bytes = 409 routes/tok × 2.405 MB/read = 983.6 MB/tok (FACTS:13,64,70). At (h=1,R=6.69,f=0.301), 24.4 tok/s requires x≤392 (DERIVED, `frame.py` grid) ⇒ miss ≤39.9% ⇒ **hit ≥60.1%** vs today's 52.0% (FACTS:14). The plan should not fund any stage until an offline policy sweep on `routes.jsonl` (FACTS:101) shows a realisable policy reaching 60.1% at 2362 shared slots; Belady (74.2%, FACTS:91) is an oracle and does not count.
- exact because: n/a — bound/measurement proposition; no engine change, greedy tokens and sampling distribution untouched.
- memory delta: 0 MB.
- gain arithmetic: DERIVED — 60.1% hit ⇒ x=392 ⇒ 24.4 tok/s at (h1,R6.69,f0.301); at today's h=0,R4.84 the same x gives only 13.8 tok/s (32.73 + 0.8056·0.699/4.84 = 149.0 ms/cycle, 2055/149.0), so h=1 and R=6.69 are mandatory co-conditions. Required +8.1 pt is 16× Hawkeye's +0.5 pt (FACTS:115) and 36% of the entire 22.2 pt LRU→Belady gap (FACTS:91).
- dead-list check: closest is "replacement: LRFU/frequency/hot-pin/layer-aware, Hawkeye +0.5 pt, horizon-limited Belady = LRU" (FACTS:115,117) — this proposes no new policy; it uses their measured *ceiling* as the negative gate. Changed condition: none claimed; if no sweep reaches 60.1%, that is a NO-GO finding, not a re-proposal.
- cheapest offline test: replay `routes.jsonl` (592 cycles × 48 layers, 8 rows × 11 routes, FACTS:101) through LRU/LRFU + any new realisable policy at 2362 slots; report hit and implied x. Sabotage: shuffle cycle order (destroy locality); hit must collapse and the gate must flip. No model load.
- confidence: **high** on the 60.1% bound (exact arithmetic from calibrated frame); **low** that any realisable policy reaches it.

### IDEA 2 — Tighten the τ bound: in the only corner that clears 24.4, wider verify is strictly harmful (x grows with rows)

- lens / stance: L33 / physicist (monotonicity bound on a whole idea family).
- mechanism: When h=1 and io>G, `tps = 1000R/(x(1−f))` — τ cancels, so the entire multi-candidate / wider-verify family (L10–L16) has zero upside in the regime 24.4 needs. Moreover τ>2.055 is produced by adding verified rows whose expert union grows (D15: "union grows 2.09×", `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:127`), so dτ>0 ⇒ dx>0 ⇒ dtps<0 — the lever is actively negative, not merely inert. The frame grid confirms x_needed is independent of τ at h=1 (392 at τ=2.055/2.4/2.8, f=0.301; 499 at f=0.45).
- exact because: n/a — bound; no engine change. (Any actual width change would still have to keep the verify acceptance rule exact; this idea argues against spending that effort.)
- memory delta: 0 MB.
- gain arithmetic: DERIVED — τ→∞ ceiling at today's bytes is 14.65 tok/s @R4.84, 20.25 @R6.69, both <24.4 even with x held flat; with the union growth x rises, pushing both lower. Corroborated by live @15GB: all-rows τ2.38 → 9.02 tok/s vs prod τ~1.93 → 14.63 (FACTS:28-29): τ rose 23%, speed fell 38%.
- dead-list check: "verify-width sweep (more rows cost more than τ gains)" (FACTS:117) and SIXTY D15 "sibling byte budget: union grows 2.09×" (`SIXTY_SHORTLIST.md:127`) — both already killed; this record upgrades them from "low value" to a rigorous sign bound in the h=1 regime, and explicitly rules out re-testing wider verify as a path to 24.4.
- cheapest offline test: from `routes.jsonl`, compute distinct experts read vs active `verify_rows` (1–8) per cycle, fit x(rows), and feed `frame.tps`; require tps monotonically decreasing in rows. Sabotage: force x flat; the decline must vanish and the bound must fail. No model.
- confidence: **high** on the τ cancellation and the sign of the coupling; **med** on the union-growth magnitude (trace measurement needed).

### IDEA 3 — h is the unmeasured ceiling: bound it by decomposing the fitted G, don't assume 0 or 1

- lens / stance: L33 / physicist (identify which bound is soft because its input is unmeasured).
- mechanism: G=32.73 ms/cycle is a *fitted* parameter (`speed_model.py`), and FACTS:48 says explicitly "No per-bucket ledger exists at 10.7 GB (NOT FOUND)". So h=0 (FACTS:26-27, gpu_ms/wall_ms=99.8%) is a measurement of *today's overlap*, not a physical ceiling. Use the only closed ledger (@15GB, FACTS:41-47) to label work data-independent of pending expert outputs: dense GGUF 15.22 + attention 1.01 + GDN 1.11 + router 0.92 + float proj 0.86 = 19.12 ms of GPU kernels, plus host staging 10.78, pickup/signal 3.48, submit gap 2.28 — an upper bound on hideable time (not transferable verbatim: @15GB fixed work is ~57.6 ms, not 32.73). Cite `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100`, FACTS:148-149) for the idle-gap census.
- exact because: n/a — measurement/bound proposition. Reordering only data-independent work keeps every input and the fp reduction order; correctness is unaffected.
- memory delta: 0 MB (a trace parse); a live instrumented run, if needed, is implementation-phase only.
- gain arithmetic: DERIVED — h=0→1 at fixed bytes gives 12.19→14.65 tok/s; h=1 + R6.69 + −12.4% bytes gives 23.12 (FACTS:138-142) — still 5% short. So h is necessary but insufficient: it must be stacked with R=6.69 and a byte/hit cut. The share of G actually hideable at 10.7 GB is NOT FOUND; no offline proof exists until a per-bucket ledger or slot trace is obtained.
- dead-list check: closest kills are "long-context/attention overlap ≤1.2%" (F8e-b) and "drafting runs inside GPU window" (`ideas-25tps/README.md:12`) — both concern specific kernels, not the fitted 32.73 ms block; D23 lend (+0.39, FACTS:121) changed arena bytes, not h. h itself has never been moved. Changed condition: none yet — h is UNTESTED, not killed.
- cheapest offline test: label @15GB kernels by dependence on expert outputs (bound only); search disk for any `SPLASH_EXPERT_SLOT_TRACE` sample and compute read-vs-kernel idle gaps. Gate: hideable ms must be ≥20 ms/cycle for h to matter. Sabotage: mark all kernels dependent; the hideable bound must collapse to 0.
- confidence: **high** that h is the binding unmeasured variable in every surviving corner; **low** that it can approach 1 (no mechanism, o≈0 measured today).

## R7 note (per spec.md:10,22)

Reachable exact ceiling is 23.12 tok/s; 24.4 is unreachable without (a) h=1 and R=6.69, which no demonstrated mechanism provides at 10.7 GB, and (b) either +8.1 pt realisable hit or f≈0.45. The single cheapest rule-bend is allowing Cached Files to grow so f→0.45 — the only corner where today's bytes already fit (x_needed 499 ≥ 472.6 → 25.74 tok/s at h1,R6.69). Cost: violates the standing "Cached Files must not rise / ≤10.7 GB" decision (spec.md:32), declined twice (FACTS:88).
