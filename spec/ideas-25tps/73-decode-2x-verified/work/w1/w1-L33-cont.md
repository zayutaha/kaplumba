# L33 — contrarian frame: every equation-level path to 24.4, tested against FACTS

Stance: contrarian. Lens L33. Read mode; no file but this report touched.

## The equation under attack

From `model/frame.py:9-16` and `FACTS.md:128-149` (all constants DERIVED/FITTED, not guessed):

```
wall_cycle = (1-h)·G + max(h·G, B·(1-f)/R)      G=32.7255 ms, R=4.84 GB/s (ceiling 6.69),
tps        = 1000·τ / wall_cycle                f=0.301, τ=2.055, x=472.6 MB/tok, B=x·τ=971 MB/cyc
```
BASE reproduces 11.88 model / 12.19 measured (`frame.py:28`). Target 24.4 tok/s ⇒ wall_cycle=84.2 ms ⇒ wall/token 41.0 ms (FACTS:32).

## Enumeration: the six movable variables, each pushed to its own ceiling

Computed by importing `model/frame.py` and calling `tps()`/`x_needed()` (pure arithmetic, no model). All values DERIVED from the calibrated constants.

| # | lever | change | tok/s at its own max | reaches 24.4? | blocker (FACTS number) |
|---|-------|--------|---------------------|---------------|------------------------|
| 1 | τ (verify width / multi-candidate) | τ→∞ | **14.65** | NO | each extra token brings its own read; io-bound rate 1000R/(x(1−f))=14.65 (FACTS:28 verify rows expensive, τ grows slowly) |
| 2 | G (faster GPU/host kernels) | G→0 | **14.65** | NO | io term alone is 140.2 ms/cyc > 84.2 ms needed; G irrelevant once io-bound |
| 3 | h (overlap SSD reads behind fixed work) | h→1 | **14.65** | NO | measured o≈0 (FACTS:26-27); no mechanism; ceil = 1000R/(x(1−f)) |
| 4 | R (SSD rate) | 4.84→6.69 | **15.31** | NO | 72 T05 ceiling 6.69 < 6.875 gate (FACTS:86, §Dead) |
| 5 | f (page-cache-served fraction) | 0.301→1.0 | **62.80** | YES in principle | f→1 needs a cache ≫ arena; growing Cached Files is forbidden (spec.md:32, FACTS:88). Not reachable at fixed memory. |
| 6 | x (bytes/token via replacement/compaction) | →Belady oracle 253.8 MB | **19.02** | NO | Belady @2362 = 74.2% hit is an ORACLE (FACTS:36-38); realisable ≈52% hit = today. |

**Single-lever verdict:** the highest a realisable single lever can give is R=6.69 → 15.31 tok/s; the highest even an *oracle* single lever gives is Belady → 19.02 tok/s (matches FACTS:143 "19.0"). **No single variable reaches 24.4.**

## The combinations the frame itself lists

| combination | tok/s (DERIVED) | FACTS cross-check |
|---|---|---|
| h=1 + R6.69 | 20.25 | FACTS 20.3 ✓ |
| h=1 + R6.69 −12.4% unused prefetch | **23.12** | FACTS 23.1 ✓ — **still 5% short of 24.4** |
| Belady + h=1 + R6.69 | 47.93 | not in FACTS (new: see IDEA 3 — τ/x coupling invalidates it) |

So even the frame's own best "free" stack (perfect overlap + full SSD rate + removing all 80.78 GB/waste) lands at 23.12 < 24.4. The target is unreachable by every combination FACTS currently sanctions.

## The one corner that does clear 24.4, and its price

`x_needed(τ=2.055, h=1, R=6.69, f=0.45) = 499 MB/tok` (DERIVED; matches FACTS:145). At that corner today's x=472.6 gives 25.74 tok/s. But it requires **three wins simultaneously**, each with no demonstrated mechanism at 10.7 GB:
- h: 0 → 1 (overlap; FACTS:26-27 says o≈0 is MEASURED, not a tuning knob),
- R: 4.84 → 6.69 (physical ceiling, 72 T05 already < gate),
- f: 0.301 → 0.45 (must serve 45% of reads from page cache **without growing Cached Files** — spec.md:32 forbids exactly this).

Drop any one and it fails: h=1+R6.69 at f=0.301 needs x≤392 (today 472.6 → 20.25 tok/s); h=0+R6.69+f0.45 needs x≤305, below what any realisable (non-oracle) policy delivers.

**The single FACTS number that makes 24.4 impossible:** FACTS:37 — Belady @2362 caps hit at 74.2% → 254 MB/tok → 19.7 tok/s. In the regime we actually have (h=0, R=4.84, f=0.301) the required x is **174 MB/tok (FACTS:144, DERIVED here), which is BELOW the oracle floor of 254.** Under today's overlap, rate and cache, 24.4 is provably impossible even with perfect replacement.

---

## IDEA 1 — τ is a dead lever in the only regime that reaches 24.4

- lens / stance: L33 / contrarian (bound, not an engine change).
- mechanism: When h=1 and io>G, `tps = 1000·R/(x·(1-f))` — τ cancels exactly. Verified numerically: `x_needed` is flat across τ (2.055→999) for every h=1 cell (284/392/361/499; see grid above), and `tps` at fixed x is independent of τ when h=1. Conversely when h=0, τ is capped at 14.65 tok/s. So the entire verify-width / multi-candidate family (L10–L16, DFlash rows) can at most amortise G (+2.5 tok/s toward 14.65) and contributes ZERO in the h=1 corner required for 24.4. `FACTS.md:28-29` (all-rows τ2.38 but 9.02 tok/s) already shows τ rising while speed falls.
- exact because: n/a — a derived bound, no engine change, output untouched.
- memory delta: 0 MB.
- gain arithmetic: DERIVED — τ→∞ ceiling = 1000·4.84/(472.6·0.699)=14.65 tok/s; at h=1 the τ derivative is identically 0.
- dead-list check: FACTS:117 "verify-width sweep (more rows cost more than τ gains)" — this is the same kill, sharpened: in the required regime τ is not merely low-value, it is mathematically inert.
- cheapest offline test: symbolic/algebraic check of `frame.tps()` with d/dτ at h=1 (already done above); no data or model needed.
- confidence: **high** — exact cancellation in the calibrated equation; corroborated by the 15 GB all-rows vs prod measurement (FACTS:28-29).

## IDEA 2 — 24.4 needs perfect overlap; treat h as the go/no-go gate, not x

- lens / stance: L33 / contrarian (reframes which lever the plan must bet on).
- mechanism: Of the six variables, only f and h have headroom to 2×, and f is forbidden (grows Cached Files). h is the sole remaining lever with mathematical leverage, yet FACTS:26-27 records o≈0 MEASURED ("gpu_ms/wall_ms=99.8%") and no engine path to hide fixed work behind SSD reads. The plan should gate on a measured SSD busy % at 10.7 GB (FACTS:149: shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events, ExpertStore.cpp:100) before funding any other lever.
- exact because: n/a — measurement/planning proposition; no output change.
- memory delta: 0 MB.
- gain arithmetic: DERIVED — with h=0 the x budget is 174 MB/tok < Belady floor 254 (impossible); with h=1 the budget is 392 (still needs −17% bytes and R=6.69). Crossing h from 0→1 is the difference between "provably impossible" and "conceivable."
- dead-list check: closest is 70 T30/D23 ("overlap", FACT:121 D23 lend +0.39 inside spread) — but those changed arena bytes, not h; no prior test has moved h. Changed condition: none yet; therefore h remains UNTESTED, not killed.
- cheapest offline test: parse an existing `SPLASH_EXPERT_SLOT_TRACE` (if any sample exists on disk) for read_start/finish gaps vs kernel intervals; otherwise this requires one instrumented live run (implementation phase only).
- confidence: **high** on the bound, **low** that h can actually be moved (no mechanism identified).

## IDEA 3 — the frame's τ↔x independence is false; re-price every τ-combo before trusting it

- lens / stance: L33 / contrarian (attack the model's internal consistency).
- mechanism: `frame.py:31-35` gives a *larger* byte budget as τ rises (e.g. h=0/R4.84/f0.30: x_needed 174→284 as τ→∞). That assumes x stays fixed while τ grows. But τ is produced by adding verified rows, and a sibling row reads a disjoint expert set: the union grows 2.09× (70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md:128, "D15 sibling byte budget: union grows 2.09×"). So raising τ RAISES x — the opposite of the budget assumption. Every combo in the frame that pairs higher τ with a Belady or compaction x (e.g. "Belady + τ2.8") is optimistic. The coordinator must re-run the stack forecast (R6) with x = f(τ), not x ⟂ τ.
- exact because: n/a — a correction to the forecast model; no engine change.
- memory delta: 0 MB.
- gain arithmetic: GUESS magnitude (needs the routes.jsonl union-vs-rows measurement). Direction is DERIVED: dτ↑ ⇒ drows↑ ⇒ dexpert-union↑ ⇒ dx↑, so the τ-budget column at τ>2.055 overstates reachability. E.g. the "Belady + h=1 + R6.69 = 47.93 tok/s" number above is an artifact of holding x=253.8 while τ grows; it is not achievable.
- dead-list check: distinct from FACTS:117 verify-width kill (that killed τ as a speed lever); here τ is killed as a *byte-budget* lever, because its byte cost cancels its amortisation benefit.
- cheapest offline test: from `69…/t3/oracle/routes.jsonl` (FACTS:101), for each cycle compute distinct experts read as a function of active `verify_rows` (1–8); fit x(τ). Feed that into `frame.x_needed` and check whether any τ>2.055 corner still clears 24.4. Pure offline, no model.
- confidence: **med** — direction is structural; magnitude needs the routes measurement.

## Rule-bend to report under R7 (per spec.md:10,22)

Best exact plan tops out at **23.12 tok/s** (frame's own max sanctioned combo). The cheapest single rule-bend that clears 24.4 is **letting the OS page cache (Cached Files) grow** so f can reach ~0.45: at (h=1, R=6.69, f=0.45) the byte budget is 499 > today's 472.6 → 25.74 tok/s. Cost: violates the standing "Cached Files must not rise / ≤10.7 GB total" user decision (spec.md:32) and needs h=1 + R=6.69 as well, so it is not a one-switch fix — it is the enabling rule for the only surviving corner. Named but **not** recommended here: the user has declined it twice (FACTS:88).
