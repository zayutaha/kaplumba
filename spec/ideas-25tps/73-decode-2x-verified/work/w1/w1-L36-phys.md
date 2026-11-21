# L36 — speculative decoding for offloaded MoE — stance: physicist

## Bound first (the real answer for this lens)

Use the calibrated frame (FACTS.md:128-149): `wall_cycle = G + B·(1−f)/R`, `G = 32.73 ms`,
`R = 4.84 GB/s`, `f = 0.301`, `B = MB/token × τ`. At BASE (FACTS.md:14-15) MB/token=472.6, τ=2.055,
so B=971 MB, SSD=140.3 ms/cycle, wall=173.0 ms/cycle → 11.9 tok/s (vs 12.19 measured, 2.5% low — inside
calibration).

Speculative decoding only changes τ (committed tokens per verify cycle). All it can do is drive `G/τ → 0`
(i.e. `h = 1`). Rewriting per token:

```
tok/s = 1000 / ( G/τ  +  MB/token·(1−f)/R )
```

As τ→∞, the SSD term is the floor:

- τ→∞, R=4.84, f=0.301 → **14.65 tok/s** (matches FACTS frame "hide all fixed time = 14.7", FACTS.md:138, DERIVED).
- τ→∞, R=6.69 (SSD ceiling), h=1 → **20.25 tok/s** (matches "h=1 + 6.69 = 20.3", FACTS.md:140, DERIVED).

**So the absolute ceiling of this entire lens is 20.3 tok/s — below 24.4 — and that is with infinite τ, full
overlap and a 38% faster SSD, i.e. three things none of which this lens delivers.** At realisable τ (~2.05)
and today's overlap the speculative contribution is ≤ ~2.5 tok/s on top of 12.19. To reach 24.4 the frame
requires MB/token ≤ 392 even at h=1,R=6.69,f=0.30 (FACTS.md:144-145): the bytes cut must come from lenses
A/E/C, not from speculation. Speculation is a second-order *amortiser* of G, not a path to 2x.

Why adding rows does not escape this (MEASURED offline, `routes.jsonl`, 28,416 route records; streamed with a
`python3` json counter over `selected`/`inverse`, no file loaded whole). Distinct routed experts in the union
per layer as active verify rows go 1→8: **10.00, 15.96, 21.01, 26.20, 31.01, 36.30, 41.23, 44.13** —
a **4.41× byte growth** for rows 1→8 (top_k=10, so 10 experts/row). Live τ for rows 2.28→7.97 grows only
1.93→2.38 (FACTS.md:29), so bytes-per-committed-token rises ~1.85× and tok/s falls 14.63→9.02 (FACTS.md:29,
F8a-a:89). Tree / multi-candidate verification pays the union's bytes before acceptance is known; rejected
rows' reads cannot be cancelled (F8a-a:20, R13).

## Idea records: **0** (zero)

No literature method in L36 survives the bound or the dead list:

- **Expert-aware / cache-aware candidate rescoring** (the "speculative decoding for offloaded MoE" family:
  residency-biased drafts, draft-guided retention, expert-aware verify selection) — closest kill F8a-b:8
  (NEXT 2/7) and F8a-b:54 (32 V2): oracle retention ceiling **+3.5% < +5% gate**; full-row residency rare
  (33: 11.6% of cycles at L=0, 0% at L≥1, oracle τ ceiling +2.9%, F8a-a:92). Exact in principle (any q and
  any verified-row subset keeps the distribution), but the byte/timing gain is bounded and already dead.
- **Tree drafts / multi-candidate verify** (SpecInfer/RRSw-style) — closest kill F8a-b:35 and F8a-a:89:
  unconditional tree verify KILL; more rows `all` = 237 ms/cycle vs 112, τ 2.38 vs 1.93, 9.02 vs 14.63
  tok/s (−38%). Production cap kSampledMaxRows=4 is non-binding (F8a-a:44, F8a-a:88).
- **Speculative admission isolation / skipping unverified rows' reads** — F8a-b:38, F8a-a:45: −9 to −13.5%
  tok/s, hit −7 to −11 pt, MB/cycle +9–44%; and the engine already does lazy per-row reads (F8a-a:73).

The changed-condition clause (WORKER-RULES #7) is not met: no new measurement invalidates these kills, and the
physicist bound proves the family is capacity-limited rather than overlooked.

### Near-miss deliberately NOT proposed
A cache-aware *proposal* reweight toward resident experts (exact for any q) is L12's assignment, not L36's,
and is already covered by the expert-aware-candidate kill above (F8a-b:8). I do not duplicate it.

### Cheapest offline test that would finally close this lens
Already run and shown above: stream `routes.jsonl` and tabulate union-distinct and NOMISS counts vs
`verify_rows[0]`. It proves union bytes rise 4.4× while τ rises ≤1.23×, so no exact row/tree selection can
make speculation net-positive on bytes/token. No model run needed (WORKER-RULES #1).

### Confidence
**High** — the bound is arithmetic on coordinator-calibrated FACTS numbers, reproduced to 2.5%, and every
realisable variant is independently killed in the F8 dead-list reports with numbers.
