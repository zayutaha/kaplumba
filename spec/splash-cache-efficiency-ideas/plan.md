# Plan

## Architecture of the programme

The deliverable is a **decision pipeline**, not a code feature:

```
committed traces / receipts
        |
        v
[M-family] measurement contract  --(M1)--> exposed read ms/token
        |                                    |
        |                                    v
        +--(M2)--> replay that reproduces live hit rate within 2 pt
        |                                    |
        v                                    v
[offline ranker]  policy/admission/capacity search at equal arena bytes
        |
        v
[live A/B]  interleaved, equal bytes, one model process, exactness gate
        |
        v
adopted / rejected (numbers) ->  new spec/<name>/ for implementation
```

Two gates sit between offline and live: **replay fidelity** (M2) and **byte
accounting** (H1: report added bytes, matched bytes and marginal efficiency for
every candidate set). A candidate that cannot state its `matched − wasted` plus
its measured millisecond effect does not reach a live arm.

## Data flow and interfaces

**Inputs (read-only).** `SPLASH_EXPERT_SLOT_TRACE` captures (footer-validated),
route corpora (`*.rch1`, `*.rcg1.gz`), capture receipts, score-capture artifacts
under
`spec/splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/`,
and the T0 receipt under `spec/splash-iq3-read-ahead-42-47tps/evidence/`.

**Offline replay.** Model the arena as a byte pool with per-layout slot sizes
from `block_expert_bytes.txt`, LRU and ARC, scan marking, in-flight leases and
the plan mask. Output per candidate set: candidate bytes, matched bytes,
incremental bytes, misses by taxon (M5), hit rate and per-layout occupancy.
Fidelity gate: within 2 pt of live on the same trace (R1).

**Live arm.** Native binary, `--metrics`, interleaved A/B, one process, engine
lock. Counters used: `computeReadyHits`, `residentHits`, `sourceReadyHits`,
`correctButLatePredictions`, `deadlineMisses`, `exposedGapNanoseconds`,
`demandReadBytes`, `prefetchReadBytes`, `usefulPrefetchBytes`,
`unusedPrefetchBytes`, `arenaBytes`, `slots`.

**Output.** `evidence/<date>-<idea>/` with raw receipts, plus a status line per
ID in `ideas.md` and a dated entry in `implementation_notes.md`.

## File / module touchpoints

| Path | Current behaviour | Intended change |
|---|---|---|
| `runtime/model/ExpertStore.cpp` (Splash) | Slot admission, prefetch plan, read-ahead, cold-score union | Instrument only in Phase 0; policy changes behind existing env flags |
| `runtime/model/ExpertStoreStats.hpp` | Counters incl. `computeReadyHits`, `unusedPrefetchBytes` | Add miss-taxonomy counters (M5) and per-layout occupancy |
| `runtime/model/ExpertCachePolicy.hpp` | `Lru` default, `Arc` available | Add scan-protected LRU variant (R2) behind a third value |
| `runtime/model/ExpertReadSchedule.hpp` | Read ordering | Deadline ordering (S2), coalescing (S3) |
| `runtime/model/ColdScorePredictor.*` | SCM1 reader, 8-row max, `p >= 0.05` | Precision gate (S8), per-block threshold (P11) |
| `runtime/model/SlotRecycler.*` | LRU/ARC touch/claim, ARC-only scan protection | Policy variants (R2/R3/R5) |
| `runtime/model/ExpertCandidateSelector.cpp` | Ranks and budgets candidates | Net-bytes objective (P10) scoring |
| `dev/tests/engine/` | Focused suites | New pure-helper tests for every policy and counter |
| `dev/native.mk` | Per-suite targets | One target per new suite |

All Splash edits happen in an isolated worktree with its own build directory
(`AGENTS.md` §6, §10.2 #4). This Kaplumba repo holds documentation and evidence
only.

## Sequencing and dependencies

- **P0 — Decide.** M1 (oracle pinning control), M2 (replay fidelity), M3/M4
  (counter validity). Nothing else starts until M1 answers, because its answer
  sets the value of every remaining idea: if exposed wait is ~0 ms/token, the
  cache programme collapses to capacity-only work.
- **P1 — Cheap policy wins.** R2, R1, R5, S2, S3, S8. Each is a flag plus a
  replay, then one live pair. These are the only ideas cheap enough to run
  regardless of M1's answer, because a hit-rate gain still reduces bytes.
- **P2 — Bytes per token.** C1 (variable arena) and C4 remainder. Only family
  that reduces bytes (H1). Prototype the allocator offline first; it must
  preserve leases and kernel bindings.
- **P3 — Predictors.** P4, P10, P11, P9 in that order, each scored on
  incremental precision against the H5 bar (≥50% break-even, ≥77% for 42).
  P2/P3 only if P4/P10 clear the bar.
- **P4 — Structural.** X1 verify width and X2 acceptance are the only levers
  that can reach the 4.55x compute gap; they need their own spec.
- **Throughout.** Negative results recorded at the moment of rejection.

Dependencies: M2 → all offline rankings. M1 → value of S1/S3/R*. C1 → memory
spec. X1 → kernel spec. P10 → training data + M2.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Oracle control cannot be built (52.8 GB needed) | Use exact next-block pinning; state the limitation and measure residual exposure |
| Replay cannot be reconciled to 2 pt | Report the residual, ban replay from ranking, rank only on live pairs |
| Effective 2.16 GB/s is an artefact of non-overlap | M1 separates it; I-family raises it; H3's 2.23x shrinks accordingly |
| Policy gains vanish under interleaved live A/B | Accept as noise-limited; record and move to capacity |
| Variable arena breaks kernel bindings | Fall back to per-layout pools with better sizing (C2) |
| Memory headroom is negative at 13.19 GB | Keep 9.43 GB arena; C1/C4 only |
| Another agent holds the engine lock | Wait; do offline work; never run a second process |

## Requirement → task mapping

| Requirement | Tasks |
|---|---|
| R0 read-exposure answer | T1, T2 |
| R1 replay fidelity | T3, T4 |
| R2 registry discipline | T0, T13 |
| R3 equal-byte / interleaved | T5, T6, T9, T10 |
| R4 exactness and fail-first | T7, T11 |
| R5 memory/process discipline | every live task; T12 checklist |
| R6 negative results | T13 |
| Acceptance 1–6 | T14 review |
