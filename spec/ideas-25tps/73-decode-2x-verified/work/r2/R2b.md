# R2b — the cycle seam: can exact block-0 routes be known early enough to prefetch?

Math mode. Scripts/output: `work/r2/r2-b/{csim.py,copy of work/c1/c1-a/csim.py}, seam.py, seam_dump.py,
seam_dump2.py, seam_result.json`. The original `work/c1/c1-a/csim.py` was copied, not edited.
Every number is MEASURED (from `evidence/p0/trace.slots.jsonl` / engine source / split.txt) or
DERIVED (arithmetic in `seam.py`). No model, no build, no engine run, no new hardware, no memory change.

## Bottom line

**The premise fails on source inspection.** The next cycle's verify rows are *not* known during the
seam: the DFlash draft that chooses the proposals runs at the **start of the next cycle's command**,
inside the seam, and the verify input staging that makes them CPU-visible is a host step later in
that same command. The exact block-0 route is produced by the target verify's block-0 router, which
the trace places **at the end of the seam** — only 0.173 ms (median) before the first block-0 demand
read already starts. The only block-0 reads that occur inside the seam are the shipped *speculative*
1-layer lookahead (predictions, not exact), and those have already been killed live (D30, spec 72).

The oracle bound — pretending the exact routes were known at seam start — is 8.28 ms saved
(12.72 tok/s, ×1.043) for block 0, and 10.66 ms (12.88 tok/s, ×1.057) for block 0+1. The
**exact-feasible** bound is 0.173 ms (12.20 tok/s, ×1.001). The off-by-one sabotage saves 0 ms
and returns exactly baseline 12.19 tok/s.

---

## Q1 — Earliest moment the next cycle's block-0 routes are exactly known

Source path (single command graph per decode cycle; `Runtime.cpp:4026-4160`):

```
decodeAsync(...)                         Runtime.cpp:4031
  addRopeTables                          Runtime.cpp:4096
  encodeBatchEmbedding(DraftInputTokens) Runtime.cpp:4114
  encodeDraftBatchGraph(...)             Runtime.cpp:4118   <-- DFlash draft RUNS HERE
     -> draftModel.addDecode(...)        Runtime.cpp:2694 / DFlashDraft.cpp:248-345
     -> draftModel.addSelection(...)     Runtime.cpp:2709 / DFlashDraft.cpp:146-154
        writes DecodeTensor::ProposedTokens  (DraftSelector.cpp:125,147)
  encodeBatchVerifyInput(...)            Runtime.cpp:4127   <-- host staging of "the draft's
                                             proposals, which the GPU chose"
                                             (Qwen4Steps.cpp:437-449)
  encodeTargetVerifyBatchForward(...)    Runtime.cpp:4130   <-- all 48 layers
     -> Qwen4ExpTarget::addVerify loops index=0..47     Qwen4ExpTarget.cpp:626-662
        block 0 MoE is ops::MoE::add at index 0        Qwen4ExpTarget.cpp:651-657
  encodeVerifyCommit(...)                Runtime.cpp:4134 / 2949-2955
     sampling policy -> acceptance -> target state commit -> draft state commit
```

- The proposals are written **inside** the command by the selector
  (`DFlashDraft.cpp:146-154`, `DraftSelector.cpp:147`), not at the end of the previous command.
  They become the verify rows only at the `encodeBatchVerifyInput` host step
  (`Qwen4Steps.cpp:440-449`). The anchor (last accepted token) *is* known at the end of cycle j
  (`Runtime.cpp:2953` acceptance, `:2954-2955` commits), but the draft tokens are not.
- The exact block-0 router input is computed by `addVerify`'s `index == 0` pass
  (`Qwen4ExpTarget.cpp:651-657`). The engine's "1-layer lookahead" after block 47 is explicitly
  **provisional**: `ExpertLookahead.hpp:1-9` ("Provisional values only: the exact pass rewrites
  every buffer the provisional dispatches write before it reads it"). So the block-0 speculative
  reads at the seam are predictions, not exact routes.

Trace confirmation (cycle j=183, representative middle cycle; `seam_dump2.py`, MEASURED):

```
dt (ms, 0 = last read of cycle j finishes)
 -0.861  route_begin block 47 (cycle j)        <- seam starts, SSD idle
 -0.820  route_end   block 47
 -0.807  read_ahead_plan block 0 (SPEC, source_route=11232, 10 experts)  <- prediction only
 -0.761 .. 0.000  ~30 speculative block-0 reads, all finish by dt=0
 +9.742  route_begin block 0 (cycle j+1)       <- EXACT block-0 routes first known
 +9.931  route_end   block 0
 +9.989  first block-0 demand read_start
```

Aggregated over the same-request cycle boundaries (366 cycles, 362 seams):
- last read of j → first read of j+1 (median) = **10.59 ms** (matches `split.txt` fast>6
  `boundary(47->next) 10.66 ms/cycle`, FACTS.md:161-162).
- last **demand** read of j → block-0 `route_begin` of j+1 = **12.69 ms**.
- `route_begin` → first block-0 demand `read_start` = **0.173 ms** (median).

**Answer to Q1:** the exact routes are known at the **end** of the seam, not inside it in any
usable sense; the reads already begin 0.173 ms later. The seam's ~10.6 ms is SSD-idle but
GPU/command-bound (draft, verify-input staging, layer-0 attention), so it is not a free IO window
for exact block-0 reads. The only early reads are the shipped speculative lookahead:
**29.9 speculative block-0 reads/cycle = 0.92 physical MB / 22.15 total MB per cycle** (MEASURED).

## Q2 — Physical MB and ms that *could* start in the seam, and the saving

Calibration reused unchanged: `C = 2.5 GB` page cache (c1-a, reproduces 742.1 → 739.5 MB/cycle
within 0.35%), `τ = 2.4295`, baseline cycle `739.5/4.25 + 25.3 = 199.3 ms` → 12.19 tok/s
(FACTS.md:160-162, c1-a §6). Per-cycle demand reads classified by the calibrated page cache:

| quantity (per cycle) | MEASURED/DERIVED | note |
|---|---|---|
| baseline physical MB/cycle | 739.5 | c1-a reproduction ✔ |
| block-0 **demand** physical | **35.20 MB** (42.65 MB all bytes, 54 reads) | non-speculative, issued after route_end |
| block-1 **demand** physical | **10.59 MB** (25 reads) | route depends on layer 0, no earlier than block 0 |
| block-0+1 demand physical | 45.79 MB | — |
| block-0 read time @4.25 GB/s | **8.28 ms** | 35.20/4.25 |
| block-0+1 read time @4.25 GB/s | **10.77 ms** | 45.79/4.25 |
| seam idle available | 10.66 ms (split.txt); 10.59 ms measured median | cap |
| exact-feasible window after routes known | **0.173 ms** | route_begin → first read |

Oracle (routes magically known at seam start): block-0 saves `min(8.28, 10.66) = 8.28 ms`;
block-0+1 saves `min(10.77, 10.66) = 10.66 ms`. Exact-feasible saves `min(0.173, 8.28) = 0.173 ms`.
Block-1 adds nothing beyond the cap: its route cannot be known before block 0's, and block-0+1
already saturates the 10.66 ms seam.

## Q3 — Exactness / no early state commit

- Moving a *read start time* only changes when bytes arrive in the arena staging buffers; it does
  not change any kernel input, sampling decision, or token. Acceptance and both state commits are
  in `encodeVerifyCommit` at the **end** of the command (`Runtime.cpp:2949-2955`: verify policy,
  `sampling.addAcceptance`, `encodeTargetStateCommit`, `encodeDraftStateCommitBatch`). A prefetch
  issues `read_start`/`read_ahead_start` and later `slot_published` events; it never enters that
  function. Greedy output stays token-identical and the sampling distribution is unchanged.
- Caveat that kills the oracle: obtaining the routes early enough to fill the whole seam is **not**
  a read-only change — it requires the draft graph and layer-0 attention to run earlier, and the
  draft needs the accepted anchor, which is only known when cycle j ends. So the 8.28/10.66 ms
  oracle is not reachable by data movement alone; only the 0.173 ms readout-timing shift is.

## Dead-list check (WORKER-RULES §7)

`ideas-25tps/README.md:8,13,15,18,23` (05 shadow-routing, 09 margin-overprefetch, 11
token-table-prefetch, 14 idle-turn-prefetch, 21 drafter-sampler), `67-decode-2x/spec.md:19`
("prediction/prefetch exhausted"), `SIXTY_SHORTLIST.md:61-67,91-93` (D12 layer-skip self-draft),
`72-sixteen-live-tests/tasks.md:30-33` (D30 next-layer prefetch: hit +5 pt, tok/s flat, no retry),
`FACTS.md:111-122`. The only claimed novelty — *exact* routes from draft tokens — is refuted by
Q1: the draft tokens are not available at seam start, and the existing speculative lookahead is
already the same mechanism those kills covered. **No change since the kills that revives this.**

## Constraints

No model load, no build (`WORKER-RULES §1`); only files under `work/r2/r2-b/` and the two named
report files written; no external hardware; physical memory and Cached Files unchanged (only read
timing is discussed). The simulator copy is byte-identical to `work/c1/c1-a/csim.py`.

---

## Mandatory summary table (P0 ledger: busy = physical MB / 4.25 GB/s, + 25.3 ms idle, τ=2.4295)

| lever | physical MB/cycle | Δ vs baseline | saved ms/cycle | cycle ms | DERIVED tok/s | × baseline |
|---|---|---|---|---|---|---|
| baseline (FACTS P0 / c1-a) | 739.5 | — | 0 | 199.3 | 12.19 | 1.000 |
| oracle: exact block-0 routes at seam start (unreachable, needs non-read change) | 704.3 | −4.8% | 8.28 | 191.0 | 12.72 | 1.043 |
| oracle: block-0+1 (cap = full seam) | 693.7 | −6.2% | 10.66 | 188.6 | 12.88 | 1.057 |
| **exact-feasible** (routes known, then reads start 0.173 ms earlier) | 738.8 | −0.1% | 0.173 | 199.1 | 12.20 | 1.001 |
| **SABOTAGE — prefetch wrong cycle (j+2 reads into seam j)** | 739.5 | 0% | **0** | 199.3 | **12.19** | 1.000 |

Sabotage explanation: with the prefetch shifted one cycle off, cycle j+1's block-0 demand reads
(35.20 MB physical) are never moved out of its busy path, so its busy time and cycle time are
unchanged; the saving collapses from 8.28 ms to 0 and tok/s returns to exactly baseline. The
simulation is sensitive to *which* cycle's routes are used, so the reported oracle is a real
computation, not an arithmetic constant.

**Coordinator note:** R2b contributes at most ×1.001 exact (0.173 ms) and its ×1.043/×1.057 oracle
is unattainable without violating "reads only". Treat the seam as GPU-bound, not as spare SSD time.
