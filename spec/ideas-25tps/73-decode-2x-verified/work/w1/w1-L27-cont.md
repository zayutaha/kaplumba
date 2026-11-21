# w1-L27-cont — lens L27 (host overhead per cycle), stance contrarian

## Frame attack: the equation that kills L27 before any idea

L27's whole domain is the `G` term in `wall_cycle = G + B·(1−f)/R` (FACTS.md:131).
At BASE: `G = 32.73 ms/cycle` fixed GPU+host (FACTS.md:131), `B = 472.6 MB/token × τ 2.055 =
971.2 MB/cycle` (FACTS.md:14-15, DERIVED, matches the 971 MB/cycle at FACTS.md:15),
`f = 0.301`, `R = 4.84 GB/s` → SSD leg `= 0.9712 GB × 0.699 / 4.84 = 140.2 ms/cycle` (DERIVED).
Total 172.9 ms/cycle → 1000×2.055/172.9 = 11.89 tok/s (model; actual 12.19, within 2.5%).

- Target 24.4 tok/s needs `1000×2.055/24.4 = 84.2 ms/cycle` (DERIVED). We must cut **88.7 ms/cycle**.
- **The SSD leg alone is 140.2 ms/cycle > 84.2.** Eliminating `G` *entirely* — not just the host
  part — leaves 140.2 ms/cycle = **14.7 tok/s**. That is exactly frame.py's `h=1 → 14.7`
  (FACTS.md:138). The host is a strict subset of `G`, so L27's hard ceiling is even below 14.7.
- The real non-overlappable host prize at 15 GB is **5.8 ms/cycle** (pickup+signal 3.5 + gap 2.3,
  `spec/splash-gpu-step-diet/implementation_notes.md:37`; whole host-step window 67.7 ms of which
  ~50.4 ms is SSD `finish()` wait and ~26.8 ms planning *already under the reads*,
  `...:14-20,33`). Removing all 5.8: 172.9−5.8 = 167.1 → 12.30 tok/s, **+0.41 tok/s** (DERIVED),
  matching the independent ceiling "48→1 host steps ≤+0.45 tok/s" (`69/research-agents/
  implementation_notes.md:5-6`). Zero-host ceiling is +15.5% (`.../70-sixteen-at-10gb/ideas/
  EXTREME_LOG.md:73`) → 14.1 tok/s on 12.19.
- Conclusion: **L27 cannot contribute to 24.4.** Even fusing the frame.py maximum package
  `h=1 + 6.69 GB/s + −12.4% bytes` gives 23.1 tok/s (FACTS.md:142) — still short — and that
  package's `h` is not L27 alone. The FACTS number that makes L27 impossible is **140.2 ms/cycle
  SSD leg** (DERIVED from FACTS.md:14-15,131) vs the 84.2 ms/cycle budget.

Two contrarian observations the frame usually misses:
1. **The L27 dead-list kills were measured in a different regime.** At 15 GB decode is NOT
   I/O-bound: 100% cache hits gave 15.24 vs 15.53 tok/s at 75% (`splash-pure-decode-30tps-
   research/evidence/t1-runtime-audit.md:50-56`). At 10.7 GB it IS SSD-bound (Belady alone
   → 19.7 tok/s, FACTS.md:38). Host work is therefore *further* from the critical path at
   10.7 GB than where it was already killed — the kills transfer a fortiori, not weakly.
2. **"Host overhead" is not a time cost here — it is the only potential overlap gate.** FACTS
   says `o ≈ 0` (FACTS.md:133) but does not say *why*. If host bookkeeping is what holds reads
   and fixed work serial, then L27's real value is unlocking `h`, not saving 5.8 ms. But the
   large ~27 ms host planning is already issued under the reads (`gpu-step-diet/...:20`), so
   the gate is likely already realized — see IDEA 2.

There is no per-bucket ledger at 10.7 GB (FACTS.md:48: NOT FOUND), so every L27 number above
is inherited from 15 GB or derived from the calibrated model. That measurement gap is IDEA 1.

---

### IDEA 1 — Do not fund L27; buy a 10.7 GB host ledger with the existing env-gated stamps, then close the lens
- lens / stance: L27 / contrarian (attack the frame by removing the whole lens from the budget)
- mechanism: The shipped tree already has zero-behavior-change stamps (`SPLASH_TAIL_TRACE`,
  `SPLASH_BLOCK_TRACE`, `SPLASH_READ_TRACE` with LD/RD sub-stamps; `spec/splash-gpu-step-diet/
  implementation_notes.md:4-7`). One offline instrumented cycle-log pass at 10.7 GB would split
  the 15 GB buckets (host-step window 67.7, of which 50.4 SSD wait / 26.8 under reads / 3.5
  pickup+signal / 2.3 gap; `...:14-20,33`) into the actual 10.7 GB buckets. Hypothesis to test:
  non-overlappable host ≤ 5.8 ms/cycle, i.e. L27's real ceiling is +0.4 tok/s. If confirmed,
  the plan allocates zero stages to L27 and spends the measurement budget on L17/L32 (SSD leg).
  No engine behavior change is proposed.
- exact because: stamps are env-gated and cause no behavior change (`...:6`); this idea ships
  no kernel or scheduling change at all, so greedy tokens and the sampling distribution are
  untouched by construction.
- memory delta: 0 MB (trace output only, no allocation; `...:10` notes footprint unchanged by
  stamp commits). Total stays ≤10.7 GB.
- gain arithmetic: 0 tok/s by design. This is a budget/allocation result, not a speed result.
  The number it defends: removing the 5.8 ms/cycle host prize → 172.9−5.8 = 167.1 ms/cycle →
  1000×2.055/167.1 = 12.30 tok/s, **+0.41 tok/s** (DERIVED from FACTS.md:14-15,131 +
  `gpu-step-diet/...:37`), vs the 88.7 ms/cycle cut that 24.4 requires.
- dead-list check: closest dead ideas are "48→1 host steps ≤+0.45 tok/s, high risk, timing
  claim withdrawn" (FACTS.md:120; `69/research-agents/implementation_notes.md:5-6`) and "Remove
  host round trips / sync points: pickup+signal 3.5 + gap 2.3 = 5.8 ms (5.3%) = whole prize"
  (`spec/splash-gpu-step-diet/implementation_notes.md:37`; FACTS.md:120). What changed: this does
  **not** re-propose the optimization — it re-proposes only the missing 10.7 GB measurement
  (FACTS.md:48 says the ledger is NOT FOUND), and asks the coordinator to defund the lens if the
  measurement confirms the inherited ceiling. No kill is invalidated.
- cheapest offline test: re-run the existing `SPLASH_*_TRACE` cycle-log instrumentation (no
  model load in planning — use the saved `29-cycle-reconcile/evidence/reconcile.md` structure and
  the saved `BASE` trace data) and tabulate the host sub-buckets; sabotage check: if any proposed
  host micro-opt's own bucket is <5% of the cycle, the idea must fail the ≥5% gate by construction.
- confidence: **high** — the arithmetic ceiling (+0.4 tok/s) is DERIVED from two independent
  sources that agree (frame model + gpu-step-diet measurement), and is 20× short of the needed cut.

### IDEA 2 — "Host as overlap gate (h)" — the one angle worth one line, but it is probably already shipped
- lens / stance: L27 / contrarian (find the non-obvious causal angle, then show it is already spent)
- mechanism: If host planning/staging were what keeps `o ≈ 0` (FACTS.md:133), moving it off the
  critical path would raise `h` — the second-largest lever family (frame.py `h=1 → 14.7`,
  `h=1 + 6.69 − 12.4% → 23.1`, FACTS.md:138-142). The candidate is `D1`: move pre-read host
  planning (`ExpertStore.cpp:1866-1886`) under demand reads (`splash-overlap-expert-wait/
  implementation_notes.md:66-67`). But the source already shows early-ahead planning runs inside
  the read window (`...:25, :38`) and the *only* pre-read staging is 0.18 ms/cycle
  (`gpu-step-diet/...:20`); the D1 "high" candidate was rejected by that measurement. The
  contrarian conclusion is that the host-overlap angle is not overlooked, it is exhausted.
- exact because: pure host reordering, no change to expert reads, combine order, row selection or
  sampling (`splash-overlap-expert-wait/...:67`); even if built, output cannot change.
- memory delta: 0 MB (host reorder only). Total unchanged ≤10.7 GB.
- gain arithmetic: best case `h: 0 → 1` = 11.89 → 14.7 tok/s, **+2.8 tok/s** (DERIVED from
  FACTS.md:131,138); real case D1 rejected at 0.18 ms/cycle vs a 6.2 ms (5%) gate
  (`...:57-58`, MEASURED at 15 GB), so ~0. Neither reaches 84.2 ms/cycle.
- dead-list check: D1 "host planning before first read" is PARTIAL/top-reopen conditional on
  ≥6.2 ms movable (`splash-overlap-expert-wait/...:8-9,57-58`) — the specific changed condition
  would be "pre-read planning at 10.7 GB > 6.2 ms/cycle." That condition was then measured FALSE
  (0.18 ms/cycle, `gpu-step-diet/...:20`; also FACTS.md:120 "dispatch fusion 0.041 ms/cycle").
  Also killed: "Move pre-read host staging under SSD reads: 0.18 ms/cyc vs 6.2 ms threshold"
  (FACTS §Dead via `w0-F8e-b:35`, `w0-F8e-c:156`) and "overlap vs full execution is flat
  (11.33 vs 11.12–11.55)" (`w0-F8a-a:79`). No changed condition; do not revive.
- cheapest offline test: inspect the saved trace for `issue→finish` planning that is *not* inside
  a read window; if none exists, D1 is dead at 10.7 GB without a live run. A script that counts
  pre-read vs in-window host stamps from the existing `LD/RD` trace would prove it offline.
- confidence: **low on any gain, high on the kill** — all available source says the planning is
  already overlapped and the residual staging is 0.18 ms/cycle.

## Net answer
Zero surviving L27 ideas that can reach 24.4 tok/s, with high confidence. L27's defensible
contribution to the plan is ≤+0.4 tok/s (5.8 ms/cycle of non-overlappable host latency), and the
`h=1` optimistic bound is +2.8 tok/s — both far below the 88.7 ms/cycle cut the target requires.
The SSD leg (140.2 ms/cycle) is the binding term; the plan should fund L17/L32/L01/L10, not L27.
The only action worth taking from this lens is IDEA 1: measure the missing 10.7 GB host ledger
and formally close the lens with data.
