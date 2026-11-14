# implementation notes — 27 sim-row-ideas

## T1 row semantics (done, no model run)
- Verify block = `[pending, drafts...]` (patch `patches/all_commits_since_3724c01.patch` ~L3791,
  `TextModel::forward_verify_rows`): row 0 = pending (committed/known) token, rows 1..7 = draft positions.
- Trace evidence (`~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl`): decode records are
  `rows=8`, `selected` length 88 = 8 rows x 11 slots (10 routed + 1 shared slot 512, stride 11, row r at
  `[r*11, r*11+11)`). `row_contexts[i][3]` = absolute sequence position, consecutive per cycle
  (e.g. 127..134), so row i = position P+i.
- 22,416 decode records have `verify_rows=[3]`, 48 have `[2]`. Meaning of `verify_rows` in the trace NOT
  confirmed from source. Splash notes (`spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md` ~L391)
  say the target kernel "skips rows at or above `verify_rows` for route/miss/load work". If true, the live
  engine demands only rows 0..2 and the trace's 8-row union overstates live demand. Rows 3..7 do carry
  distinct 10-expert routings in the trace (overlap with row 0 ~2/10), so the trace logs them regardless.
- Consequence: measured 2.46 tok/cycle equals the chain model for a 3-row block (see plan.md), so the
  scenario "demand = rows < 3" is run as a sensitivity (ACTIVE=3) next to the as-logged 8-row scenario.

## T2-T5 build and runs (offline, Ruby, nice -n 19; no model, no engine build)
- Code: `tools/sim27.rb` (from sim17 structure). Run: `cd tools && nice -n 19 env MODE=lru ruby sim27.rb ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl 93`.
  Full sweep: `nice -n 19 bash tools/run_all.sh` (~75 s) -> `evidence/results.tsv`. Sabotage: `bash tools/sabotage.sh` -> `evidence/sabotage.txt`.
- Baseline reproduction (R1): LRU layer scope 93 slots = hit 74.99%, 253,498 misses / 1,013,398 scored, 1127.4 MB/decode cycle
  = 458 MB/token at 2.46 tok/cycle. Matches sim17's 75.0% / 458. Passes.
- Parsing gotcha: prefill records have rows 1/2/4/6/8, `selected` length = rows*11 (asserted in code). Decode rows = 8 always.
- Gotcha (zsh): unquoted `$envs` is not word-split in zsh. Use `bash` for scripts (sabotage.sh first run silently ran LRU for every row; caught by reading the output).
- Sabotage bug found and fixed: the first "no-admit leak" counter only counted when the no-admit path was active, so the
  admit_all sabotage passed silently. The counter now counts any speculative-only insertion under ADMIT=none.

### Sabotage outcomes (evidence/sabotage.txt)
| control | sabotage | result |
|---|---|---|
| trunc K=4: 698.5 MB/cycle | trunc_off | abort `TRUNC NOT APPLIED: act=8 expected=4` (exit 1) |
| admit none J=3: 1562.2 MB/cycle | admit_all | abort `SPEC ADMISSION LEAK: 161674 ...` (exit 1) |
| keep oracle: 1022.1 MB/cycle | keep_inverted | abort `INVARIANT: protected expert evicted ... (859529)` (exit 1) |
All three controls exit 0. Each new path can fail.

### Results (layer scope, 93 slots; full table in evidence/results.tsv)
S8 = trace as logged (8-row union). Base LRU: hit 75.0%, 1127.4 MB/cycle, 458 MB/token.
S3 = demand from rows 0..2 only (ACTIVE=3). Base LRU: hit 75.0%, 543.3 MB/cycle.

| idea | scenario | hit | MB/cycle | MB ratio | tau_cal | tg/s spec formula (base 24.6) | tg/s calibrated (base 17.7) |
|---|---|---|---|---|---|---|---|
| LRU base | S8 | 75.0% | 1127 | 1.000 | 2.460 | 24.60 | 17.70 |
| A trunc K=7 | S8 | 74.97% | 1031 | 0.915 | 2.460 | +4.5% | +3.2% |
| A trunc K=5 | S8 | 74.9% | 815 | 0.723 | 2.458 | +16.0% | +11.0% |
| A trunc K=4 | S8 | 74.7% | 699 | 0.620 | 2.432 | +22.1% | +14.5% |
| A trunc K=3 | S8 | 75.0% | 543 | 0.482 | 2.255 | +23.7% | +12.6% |
| A trunc K=2 | S8 | 75.0% | 406 | 0.360 | 1.749 | +4.6% | -7.6% |
| B admit none J=4 | S8 | 67.9% | 1447 | 1.283 | 2.460 | -12.4% | -9.2% |
| B admit none J=2 | S8 | 64.1% | 1618 | 1.435 | 2.460 | -17.9% | -13.5% |
| B admit tail J=4 | S8 | 67.7% | 1455 | 1.291 | 2.460 | -12.7% | -9.5% |
| C keep oracle (1-cycle) | S8 | 77.3% | 1022 | 0.907 | 2.460 | +4.9% | +3.5% |
| C keep 70% precision | S8 | 77.4% | 1018 | 0.903 | 2.460 | +5.1% | +3.6% |
| LRU base | S3 | 75.0% | 543 | 1.000 | 2.460 | 24.60 | 17.70 |
| A trunc K>=3 | S3 | 75.0% | 543 | 1.000 | 2.460 | +0.0% | +0.0% |
| A trunc K=2 | S3 | 75.0% | 406 | 0.746 | 1.909 | -11.1% | -14.6% |
| B admit none J=2 | S3 | 72.9% | 591 | 1.087 | 2.460 | -4.2% | -3.0% |
| C keep oracle | S3 | 76.2% | 519 | 0.955 | 2.460 | +2.3% | +1.6% |
| C keep 70% precision | S3 | 76.2% | 518 | 0.954 | 2.460 | +2.4% | +1.7% |

## Verdicts (gate: >= +5% est tg/s, calibrated column is the decision column)
- **A verify truncation: CONDITIONAL / likely zero.** Under S8 (trace as logged) K=3 gives +12.6% calibrated, so it would pass.
  But the trace already shows `verify_rows=[3]` in 467/468 decode cycles and `tau_measured 2.46` sits right on
  tau(3)=2.449, not on tau(8)=2.67. If the live kernel skips rows >= verify_rows for route/miss/load (per
  `spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md` ~L391), the live block already is 3 rows, and
  truncation gives 0% there (S3 row). K=2 always loses. Do not build until one measured A/B in the engine
  shows whether rows 3..7 cost expert reads. This is the largest open question in this spec.
- **B speculative admission isolation: KILL.** Hit rate drops 7 to 11 points and MB/cycle rises 9 to 44%. The
  experts used only by rows >= j are reused in later cycles, so refusing to cache them costs more than it saves.
  Tail insertion does not help (same result as no-admit within 0.2 pt).
- **C draft-guided retention: KILL (ceiling below gate).** Even the oracle (perfect next-cycle lookahead) gives +3.5%
  calibrated (+4.9% spec formula). With 70% precision the result is the same (differences <0.5 pt; the sign is not
  meaningful), so precision noise costs nothing here, but the ceiling itself is below the gate. Less than the 1-cycle
  Belady headroom in spec 17, which was 87.6% hit: a 1-cycle horizon captures only a small part of it.

## Open questions (recorded, not silently resolved)
1. Does the live kernel load expert reads for rows >= verify_rows? (decides whether A is worth anything). Needs a
   measured engine A/B; not run here (drafter training running, no model load allowed).
2. Acceptance per position: model uses conditional rates 90/61/35/15/7/3/3%. Model tau(8)=2.67 vs measured 2.46. The
   calibration factor (0.92 in S8) is a single multiplicative scale, not a per-position fit.
3. The spec formula's base (50 ms SSD + 50 ms other = 100 ms cycle, tau 2.46 gives 24.6 tg/s) does not match the
   measured 17.7 tg/s. The calibrated column sets other = 88.98 ms to match 17.7. Verdicts hold under both; the
   calibrated column is stricter.
4. Positions 4..7 acceptance (15/7/3%) taken from the spec. Not measured in this sim.
