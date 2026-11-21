# L34 — Information bound, contrarian stance (w1-L34-cont)

**Bottom line (attack on the frame):** The byte/information bound does **not** forbid 24.4 tok/s, but it
rules out *any* byte-only path. At h=0 (today, overlap o≈0 — FACTS.md:133) you need ≤174 MB/token
(FACTS.md:144; model/frame.py table) but the Belady floor at 2362 slots is ≈254 MB/token
(FACTS.md:37) — so no replacement policy reaches 2x. 24.4 is byte-feasible **only** if h≈1 and R≈6.69
are both achieved (need x≤392; frame.py:19-24), and h is explicitly *uncalibrated* (FACTS.md:136-137).
The binding constraint is overlap/SSD rate, not information. Two consequences below kill whole lever
families that the frame currently leaves open.

---

### IDEA 1 — Byte floor makes overlap a hard prerequisite; cap L34 at 19.0 tok/s
- lens / stance: L34 information bound / contrarian — attack the "cut bytes to 2x" premise.
- mechanism: Use `model/frame.py:12-24` as a go/no-go gate *before* funding any replacement or byte work.
  Evaluate x_needed(24.4) at the frame corners (frame.py:30-35): at h=0,R=4.84,f=0.301 → **174 MB/token**;
  at h=1,R=6.69,f=0.301 → **392 MB/token**. The Belady floor is 409×(1−0.742)×2.405 = **253.8 MB/token**
  (DERIVED from FACTS.md:15,37,70; matches FACTS 254). Even the refined pure-expert floor
  409×0.258×2.006 = 211.7 MB/token (DERIVED; slot 2.006 MiB at FACTS.md:53) is above 174. So byte-only
  is impossible. First experiment must measure achievable h / SSD busy% via `SPLASH_EXPERT_SLOT_TRACE`
  (`ExpertStore.cpp:100`, FACTS.md:149), not another cache policy.
- exact because: analysis only; no engine change, no output change.
- memory delta: 0.
- gain arithmetic: Belady alone = 19.0 tok/s (frame.py:41; FACTS.md:38); h=1+6.69 at today's bytes = 20.25
  (frame.py:39); 24.4 needs 392 MB/token at h=1,R=6.69 and 174 at h=0 (frame.py table). Both DERIVED
  from the calibrated model (FACTS.md:129-131).
- dead-list check: closest dead idea = 69 next-use/router-lookahead eviction, KILL: "all causal policies
  captured 0–0.5 pt" of the 21.1 pt Belady gap (`w0-F8c-b.md:25`; FACTS.md:94-95); 47 reach-99%-hit needs
  3–4× RAM (`w0-F8b-a.md:16`). No byte policy can reach the 174 floor.
- cheapest offline test: re-run `python3 model/frame.py`; sabotage by forcing h=0 → 174, and by setting
  x=253.8 → 19.0; confirm both. Then census SSD busy% from the shipped slot-trace events on any saved log.
- confidence: high — algebra on the coordinator-calibrated model (3.61% in-sample, FACTS.md:129).

### IDEA 2 — τ cancels at full overlap: the whole speculative-τ family cannot reach 24.4
- lens / stance: L34 / contrarian — attack the B-lens (L10–L16) premise from the bound side.
- mechanism: In the *only* regime where 24.4 is byte-feasible (h=1, R=6.69), frame.py:15 gives
  wall = max(G, io) with io = x·τ·(1−f)/R. At x=392, io=84.2 ms ≫ G=32.7 ms, so wall = io and
  tps = 1000τ/(xτ(1−f)/R) = **1000R/(x(1−f))** — τ cancels exactly. Verified: x=392,R=6.69,f=0.301 gives
  24.42 tok/s for τ ∈ {2.055, 2.4, 2.8} (DERIVED). Therefore every τ lever (verify width, cache-aware q,
  sibling rows, multi-candidate tree) contributes **zero** once h≈1; and at h=0 the byte floor forbids 24.4
  anyway. τ work is dead in both regimes.
- exact because: algebra on the frame; no engine change.
- memory delta: 0.
- gain arithmetic: frame.py:15-16; numeric check above (DERIVED/algebra). Corroborated by empirically
  wasted τ: verify-width sweep "more rows cost more than τ gains" (FACTS.md:119), D23 +0.39 tok/s inside
  spread (`72-sixteen-live-tests/tasks.md:17-19`), sibling rows τ 1.95→3.14 only conditional
  (`w0-F8c-b.md:75`).
- dead-list check: verify-width sweep and D23 (FACTS.md:119,121) — but the new claim is stronger: they are
  not merely "small", they are structurally zero at the target regime, because τ drops out of wall time.
- cheapest offline test: add to frame.py the assertion tps(τ_a,h=1)==tps(τ_b,h=1); sabotage by setting
  h=0 and watch τ reappear (proving the assertion is testing the right branch).
- confidence: high — exact algebra, confirmed numerically; applicable whenever io>G, which holds here.

### IDEA 3 — The frame's "−12.4% unused prefetch → 23.1" is double-counted
- lens / stance: L34 / contrarian — attack a FACTS/frame lever others take as free.
- mechanism: FACTS.md:13 measures 80.78 GB unused prefetch (12.4% of all reads) and frame.py:38-39 treats
  deleting it as a **free** byte cut, giving 23.12 tok/s at h=1,R=6.69. But that is the price of the hits
  read-ahead buys: 72 D30 got hit +5 pt with tok/s flat (`72…/tasks.md:30-33`) and idea 09 got +20% bytes
  with no gain (`ideas-25tps/README.md:13`) — bytes and hits are coupled, so the realized cut is <12.4%.
  Even the *idealized* 12.4% only reaches x=472.6×0.876=414.0 → 23.12 tok/s, still **22.0 MB/token (5.3%)**
  short of x≤392 (DERIVED). The dead list has no exact mechanism for that extra 5.3%: causal replacement
  0–0.5 pt (F8c-b.md:25), within-cycle dedup 0.00% real duplicates (F8c-b.md:44), lossless recoding ≤3.9%
  (F8b-a.md:18). The only untested byte lever is raising the page-cache-served fraction f without growing
  Cached Files (user-forbidden to grow): f=0.45 lowers the bar to x≤499, i.e. +22% headroom (frame.py table).
- exact because: analysis only; raising f must reuse the existing page cache, not grow it.
- memory delta: 0 (any f gain must keep Cached Files flat per spec.md:32).
- gain arithmetic: 23.12 tok/s at x=414 (frame.py:39); need 392 → 5.3% more (DERIVED); f=0.45 → 499
  MB/token (frame.py table, DERIVED).
- dead-list check: 72 D30 KILL, idea 09 KILL, 47 dedup/compress KILL, 70 dedup KILL (citations above).
  Changed condition vs those kills: none yet — this record says the 23.1 forecast is unreliable until a
  trace proves unused-prefetch bytes can be removed *without* losing read-ahead hits.
- cheapest offline test: on a saved route/read trace, compute (a) unused-prefetch bytes and (b) the hits
  attributable to read-ahead; if removing the former also removes the latter, net Δbytes <12.4% and the
  23.1 figure is killed. Sabotage: force "hits unchanged" and confirm the script then reports ≥12.4%.
- confidence: med — coupling is inferred from dead A/Bs at other configs, not measured at 10.7 GB.
