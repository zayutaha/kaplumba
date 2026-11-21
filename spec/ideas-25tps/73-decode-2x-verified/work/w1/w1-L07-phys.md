# W1 L07 — Cross-turn refill / carry-over / think-time prefetch — stance: physicist

**Verdict: 0 ideas survive.** L07 cannot contribute materially to 12.19 → 24.4 tok/s. Even a *perfect*
think-time prefetch of the first 64 tokens of every reply caps the whole-session speed at **14.15 tok/s**
(the target needs 24.4). The realisable gain is ≤+0.2 tok/s and the live variants already measured were
flat-to-negative. Details below.

## Bound derivation (the deliverable)

All numbers are from `FACTS.md` unless marked MEASURED (computed offline from saved data).

### A. Information ceiling — 67.8 tok/s, unreachable
If every byte of the next reply could be fetched during the user's think time, critical-path bytes/token → 0.
With the calibrated flags-on relation `ms/token = 14.76 + 0.142·MB/token` (`FACTS.md:20-24`), that is
14.76 ms/token → **67.8 tok/s**. This is not reachable: at think time the next prompt has not been submitted
and the reply tokens do not exist, so the first-decode-cycle router output (and everything after it) is unknown.
Think-time work can only use the conversation history or the previous turn's resident set.

### B. The carry-over window is tiny — measured on `routes.jsonl`
MEASURED (offline script, `69…/t3/oracle/routes.jsonl`, 592 cycles × 48 blocks, keyed by (block,expert);
turn boundaries from >1 s `timestamp_ns` gaps → 4 real requests at cycles 2–151, 152–307, 308–435, 436–591):

- Best case "prefetch exactly the first decode cycle's expert set and hold it through prefill" — coverage of
  later cycles by that fixed set: **cycle+1 0.61, +2 0.49, +4 0.44, +16 0.33, +64 0.27, +128 0.23**
  (mean over the 4 requests). The prefetched set stops covering most of a cycle's needs within ~4 cycles
  (≈8 tokens at τ=2.055). This is the *decay of the carry-over benefit*, independent of prediction accuracy.
- Whole-turn distinct (block,expert) pairs: 14,602 / 14,784 / 14,838 / 15,336 for requests 2/3/4/5 —
  ~6× the 2362-slot arena (`FACTS.md:53`). Per-cycle demand (1,400–2,300 pairs) already sits at/above the
  measured capacity cliff (~2064 pairs, `FACTS.md:92`), which is why baseline hit is only 52% (`FACTS.md:14`).
  A think-time refill can therefore cover only a small slice of even the *first* cycle.
- Cross-topic sensitivity: first-cycle reuse from the previous request was 6.5% for the one topic-change
  request vs 77.5–97.5% for the topic-continuous ones. Carry-over value is all-or-nothing on topic continuity,
  which the engine cannot know in advance. Caveat: this trace is an 8-row verify scenario (mean τ≈2.966),
  not the shipped sampled τ=2.055; the *decay shape* is informative, the absolute hit levels are not (L06
  report §4 makes the same caveat).

### C. Hard bound for a 64-token carry-over window — 14.15 tok/s
Even granting the spec-45 sim's generous **first-64-token** benefit window (`45-multiturn-cache-carryover/spec.md:4-7`),
and *perfectly eliminating every byte* for those 64 tokens of a 384-token reply (64/384 = 17% of tokens):

```
MB/token = 472.6 × (1 − 64/384) = 393.8            (FACTS.md:14)
ms/token = 14.76 + 0.142 × 393.8  = 70.7           (FACTS.md:24)
tok/s    = 1000/70.7               = 14.15
```
Target 24.4 tok/s needs 41.0 ms/token = **184.7 MB/token** (`FACTS.md:32-33`). A 64-token window cannot
close even half the gap. Granting a much larger half-turn window (192 tokens) still only reaches 20.70 tok/s.

### D. Realisable gain — ≤+0.2 tok/s, measured ≤0
Convert the spec-45 sim's best first-64 hit gain (+5 pt; first-16 +5–6 pt, first-64 +1.5 pt,
`45-multiturn-cache-carryover/spec.md:4-7`) with FACTS bytes:
- +5 pt hit on 64 tokens saves `409×0.05×2.405 = 49.2 MB` per affected token (`FACTS.md:14,70`);
  amortised over 384 tokens → 464.4 MB/token → 80.7 ms → **12.39 tok/s (+0.20, +1.7%)**.
- +1.5 pt (the realistic first-64 sim number) → **12.27 tok/s (+0.08)**.
- Live 45(a) "protect decode slots through prefill" measured first-64 hit ≤2 pt, tok/s 8.65 vs 8.80
  (−0.15, inside spread), TTFT +12.7%/+10.5% (`w0-F8b-b.md:9`; `70/SIXTY_LOG.md:455-460`).
- D30 prefetch: hit +5 pt but tok/s flat (`FACTS.md:114`; `72/tasks.md:30-33`: A 9.095 vs B 9.055) — the
  host stage is not the bottleneck, so shifting bytes off the critical path without reducing bytes fails.

**Conclusion:** every realisable cross-turn mechanism changes only the first few cycles of a turn; the session
metric is dominated by the remaining 90%+ of cycles. L07 gives ≤+0.2 tok/s at best, versus the +12.21 needed.

## Dead-list check
| closest kill | verdict | reason | source |
|---|---|---|---|
| 14 idle-turn-prefetch (hot pins refill) | KILL | hot pins lose 7.5 hit pts in sim; prefill-hot ≠ decode-hot | `w0-F8a-b.md:19`, `w0-F8c-a.md:14`, `17-cache-policy-simulator/implementation_notes.md:30` |
| 45(a) protect decode slots in prefill | KILL (live) | first-64 hit ≤2 pt, tok/s −0.15, TTFT +12.7% | `w0-F8b-b.md:9` |
| 45(b) idle restore / I3 refill | PARTIAL, never built | R0 died on process collision; T20 gated off since R0 unsupported | `w0-F8b-a.md:11`, `w0-F8b-b.md:10`, `45-multiturn-cache-carryover/evidence/r0.log:1-2` |
| 67 cluster (shadow routing / margin overprefetch / token-table prefetch / idle-turn pins) | KILL | accuracy gate missed; +20% bytes flat; −7.5 hit pt | `w0-F8c-c.md:19` |
| 05/09/11/36/38/39/46, 72 D30 | KILL | prefetch/prediction: hit +5 pt, tok/s flat | `FACTS.md:114` |

Changed condition since these kills: none that helps. The 10.7 GB config has a *smaller* arena (2362 slots vs
15 GB's 4464) and a page-cache L2 (`FACTS.md:10,17`), both of which shrink — not grow — the marginal value of
refilling the Metal arena from SSD. 45(b) is the only unmeasured variant, and §C bounds it at +0.2 tok/s even
under a perfect first-64-token prefetch, so it cannot change the go/no-go.

---

### IDEA think-time refill of previous-turn tail experts (after prefill, cancel on request) — **BOUNDED; not worth a kill-test slot**
- lens / stance: L07 / physicist
- mechanism: during the inter-turn gap, reload the previous turn's last-cycle experts into the arena; hold them
  through the next prefill and into the first decode cycles, with a strict byte budget and cancellation on the
  new request. This is the unbuilt 45(b) variant, minus the TTFT-costly "protect through prefill" pin of 45(a).
- exact because: changes only which experts are resident; gate/up/down values and all arithmetic are unchanged,
  so greedy tokens and the sampling distribution are identical.
- memory delta: 0 B (same 4.969 GB arena, same 4950M budget).
- gain arithmetic: DERIVED bound §C — even *perfect* first-64-token prefetch = 14.15 tok/s (<24.4);
  realistic +1.5–5 pt hit on first 64 tokens = +0.08…+0.20 tok/s (`FACTS.md:14,24,70`); live 45(a) = −0.15.
- dead-list check: closest = 45(b) PARTIAL (never built) and 14 idle-turn-prefetch KILL (`w0-F8b-b.md:10`,
  `w0-F8a-b.md:19`). Changed condition: none; and §C bounds the upside far below the kill bar regardless.
- cheapest offline test: already run — the decay/coverage script above on `routes.jsonl` shows the best-case
  prefetch set covers only 44% of cycle+4 and 27% of cycle+64; no rebuild or model needed.
- confidence: high — bound is closed from FACTS numbers and the offline trace; measured live variants are flat.

**Final: 0 ideas from L07 are worth a kill-test slot.** For R6 the usable output is a negative constraint:
stack forecasts must not assume more than **+0.2 tok/s** from cross-turn carry-over or think-time prefetch, and
any plan counting on it for the 24.4 target is already dead on the byte arithmetic.
