# Plan
Copy sim17.rb -> tools/sim27.rb; add per-row selected sets; implement A,B,C as modes; run layer scope 93 slots; trace ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl.
R1->T2-T4, R2->T5, R3->T6.

## Implemented (as built)
- `tools/sim27.rb`: rows parsed per record (stride 11 = 10 routed + shared 512). Modes `lru|trunc|admit|keep`.
  Layer scope, one pool of SLOTS per layer. Decode only scored. LRU stamp order identical to sim17.
- `tools/run_all.sh` regenerates `evidence/results.tsv` (both scenarios). `tools/sabotage.sh` -> `evidence/sabotage.txt`.
- Scenarios: `S8` = demand is the 8-row union as logged (sim17 assumption). `S3` = ACTIVE=3, demand is rows 0..2 only
  (sensitivity for the splash-notes claim that rows >= verify_rows are skipped for route/miss/load).

## Acceptance model (assumption)
- Conditional accept rate of draft i: c = [0.90, 0.61, 0.35, 0.15, 0.07, 0.03, 0.03] (positions 4..7 from the spec).
- tau(rows) = 1 + sum_{i=1}^{rows-1} prod_{j<=i} c_j. tau(8)=2.672, tau(3)=2.449, tau(2)=1.900.
- Calibrated to the measured 2.46 tok/cycle: tau_cal = 2.46 * tau(rows)/tau(base rows of scenario).
- Speed: cycle = 50 ms * MB_ratio + other; tg/s = tau_cal / cycle. Two readings of `other`:
  spec formula other=50 ms (base 24.6 tg/s, does not match measured 17.7); calibrated other=88.98 ms (base 17.7).
  Gate (>= +5%) is reported for both; the calibrated column is the decision column.

## Requirement -> task map
- R1 (hit%, MB/cycle, MB/token, baseline 75.0%): T2 (A), T3 (B), T4 (C); baseline row in results.tsv.
- R2 (sabotage per new path): T5 (`evidence/sabotage.txt`).
- R3 (tg/s + verdict): T6.
