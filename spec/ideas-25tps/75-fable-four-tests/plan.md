# Plan — spec 75

## Inputs (read-only; absolute paths under /Users/zayaantaha/coding/kaplumba unless ~)
- Per-row routes: `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (82 MB, 28,416 decode routes ≈
  592 cycles × 48 blocks). Each record has `rows: 8`, `verify_rows: [v]` (rows < v accepted), and `selected`: 8 rows ×
  (10 experts + the sentinel 512). See `spec/ideas-25tps/73-decode-2x-verified/work/r4/r4-c5.md` §1.
- Slot/read trace at the 10.7 GB config:
  - `spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl` (600 MB);
  - `spec/ideas-25tps/74-expert-major-layout/evidence/gate0/trace/trace.slots.jsonl` (608 MB).
  Event schema: `spec/ideas-25tps/73-decode-2x-verified/assign/C1.md`.
- Calibrated simulator `spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-a/csim.py` (copy it, do not edit it). It
  reproduces 739.5 MB/cycle LRU at C = 2.5 GB. The fixed MIN-harness note is in `work/r4/r4-c2.md` §"Harness bug".
- Drafter data (for T1 draft probabilities): `~/.kaplumba/data/draft-proofreader/` (`index.json`,
  `draft_reference.bin`).
- Engine source, read-only: `~/.kaplumba/dev/wt-59-t4i` (runtime/, Metal shaders).
- Live runs:
  - `spec/ideas-25tps/74-expert-major-layout/bench/live.sh` pattern;
  - `spec/ideas-25tps/69-ten-gb-no-loss/bench/run69.py`;
  - `spec/ideas-25tps/bench_common/gpujob.py`;
  - `spec/ideas-25tps/72-sixteen-live-tests/assert_config.sh`.

## Execution
- One agy job per test, each in its own worktree `~/.kaplumba/dev/wt-75-tN` (branch `wt-75-tN`), launched via
  `bench_common/cxjob.py`.
- Outputs go ONLY to `<worktree>/spec/ideas-25tps/75-fable-four-tests/evidence/tN.md` and `evidence/tN/`. The
  coordinator copies them into the main tree and commits.
- T1, T2 and T3 are offline and run in parallel. T4's live part is the only model load.

## Requirement → task
R1→T1, R2→T2, R3→T3, R4→T4.

## Risks
- routes.jsonl comes from a different run than the slot traces. Price row bytes with the csim hit model, and say so.
- Draft probabilities may not align with routes.jsonl cycles. If no realisable signal is obtainable, T1 reports the
  oracle plus fixed-R only, and marks the realisable result UNCLEAR.
