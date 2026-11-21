# w1-L22-phys — lens L22 (GPU-side event waits / command-buffer structure / host sync), stance `physicist`

Read: WORKER-RULES, LENSES, FACTS, spec.md, `model/frame.py`, `model/speed_model.py`,
`work/w0/w0-F8b-b.md`, `work/w0/w0-F8e-a.md`, and the three existing L22 reports (cont/lite/inte).
No model run, no build, no edit outside this file. All arithmetic below is DERIVED from the
coordinator-calibrated constants unless labelled MEASURED/GUESS.

## The bound, first (this is the physicist's answer to "what can L22 give?")

The lens owns exactly one variable: `h`, the share of fixed GPU+host time `G` hidden under SSD reads
(`model/frame.py:7-9`). The calibrated frame at BASE (`model/frame.py:9`: G=32.7255 ms/cycle, R=4.84 GB/s,
f=0.301, τ=2.055, x=472.6 MB/token; measured 12.19 tok/s = 168.2 ms/cycle, `FACTS.md:12-15`):

```
io      = x·τ·(1−f)/R = 472.6·2.055·0.699/4.84 = 140.26 ms/cycle   (DERIVED)
wall(0) = G + io      = 32.73 + 140.26          = 172.99 ms/cycle   → 11.88 tok/s (model), 12.19 (measured)
io/G    = 140.26/32.73 = 4.28 > 1  ⇒  for ALL h∈[0,1], io > h·G,
so wall(h) = (1−h)G + io = 140.26 + 32.73(1−h).  The benefit is EXACTLY linear in h, capped at G.
```

Hard ceiling: **hide 100% of fixed work (h=1) → wall=140.26 ms/cycle → 14.65 tok/s, +20.2% over
12.19.** The maximum saving is `G=32.73 ms/cycle = 18.9%` of the cycle — no command-buffer rewrite or
event-wait scheme can exceed this, because hiding fixed work cannot save more than the fixed work itself.
`frame.py` reproduces 14.65 tok/s for `h=1`.

Why that misses 24.4: the target cycle is 1000·2.055/24.4 = **84.22 ms/cycle** (`FACTS.md:32`, DERIVED).
Even the ideal h=1 residual (140.26 ms) is **66.5% longer** than the target. L22's entire envelope covers
18.9 ms of the 84.36 ms/cycle that must be removed — about **22% of the required cut**. Equivalently, even
with h=1 the SSD term must still fall to ≤84.22 ms/cycle, i.e. bytes must fall to x ≤ 284 MB/token
(DERIVED: 84.22·4.84/0.699/2.055), a **40% byte cut** that L22 does not provide. `frame.py`'s table agrees:
x_needed@24.4 = 174 (h=0) → 284 (h=1, R=4.84) → 392 (h=1, R=6.69).

Reachable envelope at BASE bytes, in one line each (DERIVED via frame.py):
h=0 → 11.88 · h=1 → 14.65 · R=6.69 → 15.31 · h=1+R=6.69 → 20.25 · h=1+R=6.69−12.4% bytes → 23.12.
Even the union of every non-byte lever stops at 23.12 < 24.4.

## Realisable part (physicist's second bound)

The 32.73 ms `G` is a *fitted residual*, not a pot of idle time. On disk the only separable host-sync
money is pickup+signal 3.48 + submit gap 2.28 = **5.76 ms/cycle, and that is a 15 GB figure**
(`FACTS.md:46-47`; no 10.7 GB per-bucket ledger exists, `FACTS.md:48` = NOT FOUND). Scaled to the longer
168.6 ms cycle it is **3.4% of the cycle** (vs 5.3% at 15 GB). The only correctly implemented piece
(spec 61 T1b: 0 stale reads in 100,032 boundaries) delivered **~1.5 ms/cycle ≈1%** and is PARKED
(`w0-F8b-b.md:36`); D2 per-expert arrival gating was KILL at ≤3.2 ms (`spec/splash-overlap-expert-wait/`,
cited via `w1-L22-lite.md:37`); spin removal is arithmetic ~0 ms (`w1-L22-cont.md:28`). Also, the
"GPU 99.8% busy" that justifies `o=0` (`model/speed_model.py:27,77`) is ~95% a deliberate spin kernel
(`MetalBackend.mm:1332-1347` per `w1-L22-cont.md:24-29`), so "busy" is occupancy, not useful compute —
this makes h *uncertain*, not large; the free fit still pins o=0 (`speed_model.py:30`).

Realisable gain arithmetic (DERIVED from wall(0)=172.99 ms, frame.py:9):
hide 5.76 ms → 12.29 tok/s (+0.10, inside the ±0.2–1.0 spread, `FACTS.md:12`);
hide 1.5 ms → 11.98 (+0.0 net); hide 8.3 ms (the L18 missing-tile tail, a 15 GB GUESS proxy) → 12.48
(+0.29). No realisable number reaches even +0.5 tok/s robustly.

---

### IDEA 1 — Envelope law: cap L22 at `G` in the R6 stack and keep the byte-cut requirement explicit
- lens / stance: L22 / physicist (bounds; a planning rule, not an engine change).
- mechanism: in `model/frame.py`/R6, price L22 strictly as `Δwall = h·G` with `G=32.7255 ms/cycle`
  (`frame.py:9`) and `h ∈ [0,1]`. Prove the linear regime once (`io/G=4.28>1` at BASE, see preamble), then
  forbid any stack row from crediting L22 with more than 32.73 ms/cycle or from counting it as a
  substitute for a byte lever. Delete/flag every row whose 24.4 claim relies on `h=1` without a
  measured byte cut: at BASE bytes h=1 is only 14.65 tok/s, and h=1 requires x ≤284 MB/token anyway.
- exact because: pure arithmetic on existing calibrated numbers; no kernel, buffer, routing, quantisation or
  sampling code is touched, so greedy tokens and the sampling distribution are unchanged.
- memory delta: 0 MB. Total stays ≤10.7 GB.
- gain arithmetic: DERIVED above — wall(h)=140.26+32.73(1−h); h=1 → 14.65 tok/s (+20.2%), hard cap
  32.73 ms/cycle=18.9% of the 168.2 ms cycle; target cycle 84.22 ms; h=1 still 66.5% above target;
  byte cut of 40% needed even at h=1. frame.py output confirms 14.65/20.25/23.12 and x_needed
  174/284/392 at (h,R)=(0,4.84)/(1,4.84)/(1,6.69).
- dead-list check: closest = 61 one-CB + GPU event waits, PARKED ~1.5 ms/cycle reopen only at ≥4 ms
  (`w0-F8b-b.md:36`); 70 persistent kernel/reader events +3–5% ceiling; 39 early submit −0.5%
  (`FACTS.md:115-116`). This idea re-proposes none of them; it records the ceiling that already killed
  them. Changed condition: NONE — the 10.7 GB cycle is longer (168 vs 123 ms), so G is a smaller share,
  which tightens the bound.
- cheapest offline test: run `python3 model/frame.py` and check the single-lever table prints
  14.65 / 20.25 / 23.12 and x_needed 174/284/392; sabotage by setting G=0 in a copy and confirm the
  h=1 row collapses to the h=0 row (proving the script actually uses the fixed-work term).
- confidence: high — follows directly from the coordinator-calibrated frame constants and is invariant to
  any engine detail.

### IDEA 2 — Price the realisable host-sync money at 10.7 GB; fund nothing beyond a 4 ms/cycle gate
- lens / stance: L22 / physicist (the realisable part of the envelope; mostly a kill-with-reopen-gate).
- mechanism: treat the only separable fixed-work components — pickup+signal 3.48 ms, submit gap 2.28 ms
  (`FACTS.md:46-47`), one-CB fusion ~1.5 ms (`w0-F8b-b.md:36`), arrival gating ≤3.2 ms — as competing
  for the *same* read window, not additive. Do not fund a command-buffer/event-wait stage unless an
  offline replay of `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100`,
  `FACTS.md:149`) against the host-step spin windows (`MetalBackend.mm:1332-1347`) shows ≥4 ms/cycle of
  genuinely hideable host work at 10.7 GB (spec 61's own reopen gate). Freeze the shipped
  `SPLASH_EXPERT_EXECUTION=overlap` + `DEFER_AHEAD_WAIT` stack (`FACTS.md:10`), which already measures
  full overlap (11.330 vs 11.331 tok/s, `w1-L22-inte.md:22-24`).
- exact because: no engine change is funded by this idea; the shipped overlap stack is the identity-tested
  one (`FACTS.md:73-80`), so outputs cannot regress. If the gate passes, any later stage keeps the same
  kernels, fixed combine order and sampling, so it remains bit-identical.
- memory delta: 0 MB (no stage funded; a future one would reuse existing scratch and stay ≤10.7 GB).
- gain arithmetic: DERIVED — 5.76 ms is 3.4% of the 168.58 ms measured cycle (168.58 =
  1000·2.055/12.19, `FACTS.md:12,15`) vs 5.3% at 15 GB; hide 5.76 ms → 12.29 tok/s (+0.10, inside
  spread); hide only the demonstrated 1.5 ms → 11.98 (+0.0). L18's 8.3 ms tail is a 15 GB GUESS proxy
  (1−0.52 miss × 16.68 ms MoE op timer, `FACTS.md:14,43`) → 12.48 tok/s (+0.29) even if fully hidden.
- dead-list check: closest are 61 T1b PARKED (≥4 ms gate), 70 +3–5% ceiling, 39 −0.5%, dispatch fusion
  0.041 ms/cycle (`FACTS.md:119`), D2 arrival gating KILL at ≤3.2 ms, spin removal ~0 ms
  (`w1-L22-cont.md:28`). Changed condition: longer 10.7 GB cycle makes each fixed money amount a
  *smaller* fraction — the old kills are strengthened, not weakened. No re-proposal.
- cheapest offline test: stdlib script over `BASE_1/result.json:status_delta` (total_gpu_ms=112,523,
  total_host_spin_gpu_ms=106,818 → spin 94.93% MEASURED/DERIVED, `w1-L22-cont.md:22-25`) plus the saved
  slot trace; compute hideable host ms/cycle and apply the 4 ms gate. Sabotage: drop the spin counter
  and confirm the script no longer reproduces 94.93%, so the claim is tied to the field under test.
- confidence: high on the bound and the 3.4% share; med on the offline trace being present in BASE_1
  (if absent, report NOT FOUND and keep h=0 / no L22 stage funded).
