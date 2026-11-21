# L24 — Drafter placement (run the drafter inside SSD-bound phases) — physicist

**IDEA RECORDS: 0.** I derive the hard upper bound this lens can possibly give and show it is
~1–2% of wall time (and the whole overlap family is capped at 14.65 tok/s), then show the
realisable part is ~0 because the drafter is already placed ahead of the reads and the reads
structurally depend on it. Numbers are DERIVED from FACTS / `model/frame.py` unless marked.

## 1. Upper bound from the calibrated frame (the most this lens can give)

Frame (FACTS.md:128-149, implemented `model/frame.py:9-16`):
`wall_cycle = G + B(1-f)/R`, with `G = 32.7255 ms/cycle` fixed GPU+host, `R = 4.84 GB/s`,
`f = 0.301`, `τ = 2.055`, `x = 472.6 MB/token` (FACTS.md:131-133; frame.py:5,9).
L24 can only change the `h` term — the share of G hidden under SSD reads. Everything else it
touches not at all (`FACTS.md:147`: the levers that reach 24.4 are bytes, page-cache share f,
and SSD rate R).

Arithmetic (I ran `model/frame.py`; B = x·τ = 971.2 MB/cycle, io = B(1-f)/R = 140.26 ms/cycle,
wall = 172.99 ms/cycle):

```
DERIVED                                   tok/s      vs measured 12.19
BASE (frame predicts 11.88, measured 12.19)... 11.88   —
hide whole drafter, d = 5.5 ms (GUESS) ....... 12.27   +0.7%
hide whole drafter, d = 6.0 ms (GUESS) ....... 12.31   +1.0%
hide whole drafter, d = 7.0 ms (GUESS) ....... 12.38   +1.6%
hide ALL of G (h = 1, absolute family ceiling)  14.65   14.65 << 24.4
```

- The drafter is a **GUESS** of 5.5–7.0 ms (FACTS.md:48; `w0-F2-b.md:20`, labelled GUESS there;
  folded into dense GGUF 15.22 ms, NOT SPLIT OUT — `w0-F2-b.md:19`). Even optimistically hiding
  **all** of it removes ≤7 of 168.2 ms/cycle (FACTS.md:15) → **≤+1.6%** against the measured
  baseline. (Against the frame's own 11.88 baseline the same hides give +3.3–4.2%; the honest
  figure is the small one, because the frame under-predicts today.)
- This lens is a strict subset of the `h` lever. Even the **full** h=1 (delete all GPU+host time,
  not just the drafter) yields only 14.65 tok/s (DERIVED; FACTS.md:139 quotes 14.7) — still
  1.66× short of 24.4, before any byte cut. 24.4 needs 41.0 ms/token (FACTS.md:32) and
  ≤185 MB/token (FACTS.md:33) or ≤174–499 MB/token depending on h/R/f (FACTS.md:144); L24
  changes none of x, f, or R.
- The SSD read term (140 ms) is ~4.3× the entire fixed block (32.7 ms). The drafter is <1/4 of
  that block, so it is <1/17 of the cycle. There is no arithmetic path from a <6% mass to a 2×
  speedup without changing bytes/token.

## 2. The realisable part, and why it is ~0

Even the small bound above is not collectable, for two independent reasons:

- **Already placed.** Dispatch is one `CommandGraph` submitted as one command
  (`Runtime.cpp:4114-4130`, submitted 4156): rope → draft embed/mask → DRAFT forward + 7×16
  selection + verify-row choice (4118-4120) → target verify forward with per-layer expert
  loads (4130) → commit (4134). Dead item 12 is **DONE**: "CPU tail 2.2 ms/cycle (1.5%);
  drafting runs inside GPU window" (`README.md:16`; `w0-F8a-b.md:17`). `ResidentSplitOverlap`
  already reads missing experts while the GPU computes resident tiles
  (`spec/splash-overlap-audit/report.md:29`). There is no unclaimed idle window for the drafter.
- **Hard data dependency.** The verify-row choice produced by the drafter determines which
  experts are read, so expert reads are encoded *after* the draft graph (`Runtime.cpp:4122,4130`
  follow 4118-4120). The drafter cannot run inside the reads it causes in the same cycle, and
  cross-cycle it needs the committed token + updated state, available only after verification.
  Speculative draft-from-anchor with discard is D17: P(all accepted) 3.5–7.2% → KILL
  (`w0-F8d-a.md:21`, `SIXTY_SHORTLIST.md:128`).
- **Contention tax (physicist caveat).** Hiding GPU work under SSD reads is not free on Apple
  silicon: both traverse the memory controller. The drafter reads ~0.5 GB of weights
  (FACTS.md:56). So the real gain from moving it into the read window is ≤ the 1.6% bound and
  plausibly negative — consistent with measured overlap attempts being flat/negative:
  GPU-side expert-wait overlap headroom 2.7–4.2% < 5% gate (`w0-F8e-a.md:38`), overlap-vs-full
  11.33 vs 11.12–11.55 tok/s (`w0-F8a-a.md:79`), early spec-submit −0.5% (`w0-F8a-a.md:101`,
  `w0-F8a-c.md:51`). The h lever in the frame is explicitly **NOT calibrated** (`frame.py:6-7`,
  `FACTS.md:136`), so 14.65 is itself optimistic.

## 3. Dead-list check (changed condition: NONE)

| closest dead idea | verdict + number | source |
|---|---|---|
| 12 drafter-critical-path | DONE: 2.2 ms/cycle CPU tail, drafting already in GPU window | `README.md:16`; `w0-F8a-b.md:17` |
| 13 wavefront-verify | KILL: 0.4–1.9 ms/cycle (≤2%), ceiling 6.3% | `README.md:17`; `w0-F8a-b.md:18` |
| D17 draft during disk waits | KILL: P(all accepted) 3.52%/7.17% < 25% | `w0-F8d-a.md:21` |
| GPU-side expert-wait overlap | KILL: headroom 2.7–4.2% < 5% gate | `w0-F8e-a.md:38` |
| 39 early spec submit | KILL: −0.5%, ranges overlap | `w0-F8a-a.md:101` |
| 18 ANE-drafter | KILL + new hardware, forbidden (AGENTS §8) | `w0-F8a-b.md:23` |

No new condition on disk invalidates any of these kills (same 10.7 GB arena, same shipped
command-graph structure, no new trace). Re-proposing would violate WORKER-RULES §7.

## 4. Cheapest offline test (diagnostic only — cannot change the verdict)

To close the one NOT FOUND (drafter's GPU kernel ms, GUESS at FACTS.md:48): mine saved
`splash-exactness-recheck/evidence/T,auto/cycles.jsonl` (`gpu_command_span_ns`, `host_wait_ns`;
FACTS.md:107) for GPU-idle time during SSD wait. Caveats: those logs are @15 GB, not the
shipped 10.7 GB (FACTS.md:109), and the 10.7 GB `SPLASH_EXPERT_SLOT_TRACE` read-start/finish
events (FACTS.md:149) are a source hook, not saved data. Even a favourable split is capped at
14.65 tok/s by §1, so this cannot make L24 a stage.

## Confidence

**High** that L24 cannot reach 24.4: whole-family ceiling 14.65 tok/s (DERIVED, FACTS.md:139),
drafter-only ceiling ≤+1.6% (DERIVED from GUESS 5.5–7 ms), hard read-after-draft dependency
(`Runtime.cpp:4118-4130`), placement already DONE, and all variants dead. The only soft input
is the drafter's exact GPU ms (GUESS/NOT FOUND), but it sits inside G and is therefore bounded
by the h=1 ceiling regardless of its true value.
