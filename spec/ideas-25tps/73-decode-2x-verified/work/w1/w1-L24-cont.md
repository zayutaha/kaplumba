# L24 — Drafter placement (run drafter inside SSD-bound phases) — contrarian

**IDEA RECORDS: 0.** L24 cannot contribute to 24.4 tok/s. Three independent walls: a frame bound, a
data-dependency wall, and an already-done/dead dead-list. Details below.

## 1. What must be true for L24 to contribute — and why it isn't

L24 only moves the drafter's compute into time that would otherwise be idle while the SSD reads. For that to
matter, (a) the drafter must be a **large, separable** cost outside the fixed block, (b) there must be a
**free idle window** to put it in, and (c) it must be **independent of the reads** it would sit beside.
All three fail.

- (a) The drafter is **not separable**: it is a GUESS of 5.5–7.0 ms, folded inside the dense GGUF 15.22 ms
  op-timer bucket (`FACTS.md:43,48`; `w0-F2-b.md:20` — "unmeasured", `reconcile.md:82`). At 10.7 GB no
  per-bucket ledger even exists (`FACTS.md:48`). Its true size is **NOT FOUND**, only guessed.
- (b) There is no idle window to fill that isn't already used: the shipped `SPLASH_LOOKAHEAD_PARTIAL=1`
  already carries resident-only work through the next layer during each layer's expert load
  (`ExpertLookahead.hpp:3-8`, `FACTS.md:10,80`). "Compute during SSD wait" ships as lookahead, not as a
  free slot for the drafter.
- (c) Data dependency (below) makes same-cycle relocation impossible and cross-cycle relocation starved.

## 2. The FACTS number that makes it impossible — the frame bound

`FACTS.md:128-149` decomposes the cycle: `G = 32.73 ms/cycle` fixed GPU+host, SSD read term
`B(1-f)/R = 971 MB × 0.699 / 4.84 GB/s ≈ 140 ms/cycle`, overlap `o ≈ 0`. The whole **overlap/placement
family** (L17–L24) is bounded by the `h` lever (share of G hidden under SSD reads). Per the calibrated
frame (`FACTS.md:138`):

```
hide ALL fixed time (h=1) ............ 14.7 tok/s     <- absolute ceiling of L17-L24
hide only the drafter (d=6 ms GUESS) .. ~12.6 tok/s   <- DERIVED: 12.19/(1 - 6/168.2)
BASE ................................. 12.19 tok/s
target ............................... 24.4 tok/s
```

Even erasing **all** of G (not just the drafter) gives 14.7 tok/s — 1.66× short of target. Hiding only the
drafter's guessed 6 ms out of the 168.2 ms cycle (`FACTS.md:15`) removes 3.6% → +0.45 tok/s (DERIVED).
The read term is ~4.3× the entire fixed block, and L24 touches none of B, f, or R. **24.4 needs bytes,
page-cache share and SSD rate (`FACTS.md:144-147`), none of which drafter placement changes.**

## 3. Structural dependency (why "just move it" fails)

Shipped dispatch order (`Runtime.cpp:4114-4130`; confirmed `w0-F6-a.md:59`):

```
rope -> draft embed/mask -> DRAFT forward + 7x16 select + verify-row choice (4114-4120)
     -> decodeReads (4122) -> target 8-row forward w/ per-layer expert loads (4130) -> commit (4134)
```

- **Same cycle:** the verify-row choice made by the drafter determines which experts the reads fetch, so
  reads are *encoded after* the draft graph (4122, 4130 follow 4118-4120). The drafter cannot run inside
  the reads it causes.
- **Next cycle:** the drafter needs the committed token + updated KV state, which exist only after
  verification — i.e. after the reads.
- **Speculative overlap** (draft from the anchor before commit, discard if wrong) is exactly D17:
  P(all accepted) 3.52% top-1 / 7.17% k8, block discarded 93–96% of cycles → KILL
  (`w0-F8d-a.md:21`, `SIXTY_SHORTLIST.md:128`).

## 4. Dead-list check (changed condition: NONE)

All L24 variants are already killed; no new condition invalidates any kill:

| closest dead idea | verdict + number | source |
|---|---|---|
| 12 drafter-critical-path | **DONE**: "CPU tail 2.2 ms/cycle (1.5%); drafting runs inside GPU window" | `README.md:16`, `w0-F8a-b.md:17` |
| h4 I4 adaptive draft length roofline | **KILL**: "drafting inside GPU window, cycle SSD-bound; merges into verify truncation" | `w0-F8a-b.md:50` |
| D17 draft during disk waits | **KILL**: P(all accepted) 3.52%/7.17% < 25% | `w0-F8d-a.md:21` |
| 13 wavefront-verify | **KILL**: 0.4–1.9 ms/cyc (≤2%), ceiling 6.3% | `README.md:17`, `w0-F8a-b.md:18` |
| D12 layer-skip self-draft idle | **PARTIAL/open**: spare only 3–6 ms/cyc; self-draft phase-2 KILLED; T15 unrun | `SIXTY_SHORTLIST.md:91-93`, `72/tasks.md:55` |
| 18 ANE-drafter | KILL + forbidden (new hardware, AGENTS §8) | `w0-F8a-b.md:23` |

Re-proposing any of these violates WORKER-RULES §7 with no numbers to justify it.

## 5. Angle everyone missed

The lens is a **category error at the frame level**, not a tunable: the residual drafter cost that L24
would target is the 2.2 ms/cycle CPU tail (`README.md:16`) — already measured, already absorbed, 1.3% of
cycle. There is no unclaimed drafter latency to hide. The one genuinely unmeasured quantity is the
drafter's **GPU** kernel ms (`FACTS.md:48`, GUESS), but it is already inside G and therefore already
bounded by the h=1 → 14.7 tok/s ceiling; measuring it more precisely cannot lift L24 past that ceiling.
A coordinator who wants an "overlap" stage should fund L17/L19/L20/L23 (things that change the read term
or remove real wait), not L24.

## 6. Cheapest offline test (to revive, not to propose)

Only useful to close the NOT FOUND on drafter cost / GPU-idle window: mine saved `cycles.jsonl`
(`gpu_command_span_ns`, `host_wait_ns`; `FACTS.md:107`) for GPU-idle time during SSD wait — but it is
**@15 GB**, not the shipped 10.7 GB (`FACTS.md:109`), so it cannot price L24 at 10.7 GB. Measuring the
10.7 GB drafter kernel split needs a model run (forbidden in this phase). Even a favourable result is
capped at 14.7 tok/s by §2, so this test cannot change the zero-idea verdict.

## Confidence

**High** that L24 cannot reach 24.4: frame ceiling 14.7 tok/s (`FACTS.md:138`) + hard data dependency
(`Runtime.cpp:4118-4130`) + all variants already dead. Caveat: the drafter's exact GPU ms is GUESS/NOT
FOUND (`FACTS.md:48`), but it is bounded by the h=1 ceiling regardless.
