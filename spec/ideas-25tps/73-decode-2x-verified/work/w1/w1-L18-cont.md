# L18 — Per-arrival expert compute — stance: contrarian

## Verdict: ZERO viable ideas. This lens cannot contribute to 24.4 tok/s.

Do not spend a kill-test or an offline-proof slot on L18. Its entire mechanism is a subset of the
frame model's `h` lever (fraction of fixed GPU/host time hidden under SSD reads), and `h` is
mathematically capped far below what 24.4 needs. The dead list has also killed every concrete
variant of it at least twice. Details below.

## The FACTS number that makes it impossible

FACTS.md §Frame (`model/frame.py:37-41`, re-run above) gives the single-lever ceiling:

```
hide all fixed time (h=1)           14.65 tok/s     <- L18's absolute ceiling
SSD 6.69                            15.31
h=1 + SSD 6.69                      20.25
h=1 + 6.69 + -12.4% bytes           23.12           <- still short of 24.4
```

- BASE wall_cycle = G + io = 32.73 + 140.26 = 172.99 ms/cycle → 11.88 tok/s (measured 12.19,
  `FACTS.md:7-15,19-24`). io = B(1−f)/R = 971 MB × 0.699 / 4.84 = **140.26 ms/cycle**
  (DERIVED from `FACTS.md:15,131-133`).
- Because io (140.26 ms) ≫ G (32.73 ms), the frame reduces to `wall = (1−h)·G + io`. The maximum
  any overlap trick — including perfect per-arrival compute — can remove is the whole G = 32.73 ms,
  giving `wall = 140.26 ms → 14.65 tok/s` (DERIVED, matches `model/frame.py:37`).
- 24.4 tok/s needs `wall = 1000·τ/24.4 = 84.2 ms/cycle` (DERIVED, `FACTS.md:32`). That requires
  **io ≤ 84.2 ms**, i.e. bytes must first fall to ≤284 MB/token at R=4.84/f=0.301 (or ≤392 MB/token
  even at the R=6.69 ceiling) — see `FACTS.md:144`. That is a bytes/cache problem, not a compute
  overlap problem. L18 does not change bytes.

**Conclusion:** for L18 to matter at all, the bytes problem must already be solved by some *other*
lens. L18 is strictly second-order; it is not on any causal path to 24.4.

## Three structural reasons the realisable part is even smaller

1. **It can only hide the MoE kernel, not all of G.** G = 32.73 ms/cycle (`FACTS.md:131`); the MoE
   kernel is 16.68 ms/cycle @15 GB (`FACTS.md:42-43`). Best case h ≈ 16.68/32.73 = 0.51 →
   wall = 0.49·32.73 + 140.26 = 156.3 ms → **13.15 tok/s (+7.9%)** (DERIVED). The rest of G is
   dense GGUF, repack, GDN, attention, router, host staging and pickup/signal — none of which
   per-arrival expert compute hides.
2. **48-layer dependency chain.** Each layer's routes come from the previous layer's output; the
   only lookahead is 1-layer, resident-only (`FACTS.md:80`). Expert compute for layer l cannot be
   hoisted above layer l's router, and every read is the union over verified rows (all must land
   before the combine) — so there is a per-layer barrier and a final-layer barrier that cap the
   hideable window well below the tidy 16.68 ms.
3. **Batching is nearly free; splitting costs host steps.** Dispatch fusion is worth 0.041 ms/cycle
   (`FACTS.md:119`) and each extra host step is ~3.5 ms/cycle (`w0-F8c-a.md:98`). Per-arrival
   compute replaces one fused MoE kernel with hundreds of tiny dispatches (~404 reads/cycle from
   971 MB ÷ 2.4 MB/read, DERIVED from `FACTS.md:15,70`), so it can easily be net-negative.

## Angle everyone missed (a negative + a diagnostic)

- **Negative:** L18 is not merely low-value, it is plausibly harmful. The one measured "overlap vs
  full execution" comparison was flat (11.330 vs 11.331 tok/s; `w0-F8e-a.md:38`), and per-arrival
  gating was killed by host-step overhead (`w0-F8c-a.md:98`, `w0-F8c-c.md:49`). There is no positive
  live number anywhere on disk for this mechanism.
- **Diagnostic reframe (the only thing here worth keeping, and it is NOT L18):** the frame model's
  biggest lever family is `h` + `R`, gated by the one unmeasured quantity — SSD busy % at 10.7 GB
  (`FACTS.md:146-149`). The shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events
  (`ExpertStore.cpp:100`, `FACTS.md:149`) can measure it offline-style without a new mechanism.
  That belongs to L17/L19/L32, not to per-arrival compute. Hand the instrumentation idea there;
  do not dress it up as an L18 speed idea.

## Dead-list check (all cited)

- `w0-F8c-a.md:98`: "70: per-arrival expert compute (T4) — KILL (prior negatives); each extra host
  step ~3.5 ms/cycle." Direct kill of this exact lens.
- `w0-F8e-a.md:38-39`: GPU-side expert-wait overlap KILL (headroom 2.7–4.2% < 5% gate; flat live),
  per-expert arrival gating KILL (≤3.2 ms, ~2.7%).
- `w0-F8c-c.md:9,49`: "cold-expert compute on each arrival — PARTIAL, 6 ms saved → 16.0 tok/s
  @15 GB, stretch ≤+5%"; "per-expert arrival gating — KILL (ceiling) ≤+0.6 tok/s."
- `w0-F8a-a.md:76,79`, `w0-F8a-b.md:49`, `w0-F8a-c.md:39`: per-expert completion signal
  GUESS 1–3 ms/cycle, needs arrival spread ≥0.5 ms (never measured); overlap-vs-full flat.
- `w0-F8c-a.md:64`: "69: per-expert arrival gating — KILL ≤+0.6 tok/s."
- `w0-F8e-a.md:40`: dense fusion / host round trips / MoE tile variants KILL (≤4.6%; host 5.8 ms).

No changed condition invalidates any of these kills. Spec 73's allowance of multi-candidate verify
(`spec.md:20`) changes bytes/τ, not the overlap bound, and does not revive L18.

## Cheapest offline test (only to confirm the kill, not to prove a gain)

Run `python3 model/frame.py` (done above) — it already shows h=1 → 14.65 tok/s. Optionally replay
`SPLASH_EXPERT_SLOT_TRACE` read_start/finish events per layer to measure the actual per-expert
arrival spread; if median spread <0.2 ms (the `w0-F8a-a.md:76` NO-GO gate), per-arrival compute has
no window even to be attempted. No model load needed for either.

## Confidence

**High** that L18 cannot reach 24.4 and should be dropped: the h lever is capped at +20% in the
impossible perfect case and ~+8% realisably, every concrete variant is on the dead list with flat or
negative live numbers, and splitting batched MoE work risks net harm. Confidence is not a claim that
overlap is useless in general — L17/L19/L32 (`h`/`R` via SSD-busy measurement) remain open; only
per-arrival *compute* is a dead end.
