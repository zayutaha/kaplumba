# 73 tasks (mark [x] with commit hash; coordinator only — helpers never edit this file)

- [x] T01 Tooling: `bin/hy4pool.py`, `bin/math.sb`, `WORKER-RULES.md`. Test: a 2-job dry run (1 read, 1 math). The math
      job must fail to write outside its dir (sabotage: write to the repo root, which must be denied), and the report must be extracted.
      DONE: t01-r report extracted with correct path:line (69 notes:18,23,40 verified); t01-m write to repo root
      "operation not permitted", make blocked, result.txt written in job dir.
- [x] T02 W0 assignments `assign/W0.md` (F1–F10) + jobs `work/w0/jobs.jsonl` (3 redundant per question). Launch.
      DONE: 42/42 reports (11 needed retries after the hy4 quota throttle, ~90 min).
- [x] T03 Coordinator verifies W0: resolve disagreements by reading the cited source and spot-check ≥2 numbers per question.
      DONE: F1 totals re-derived from BASE counters; table69 re-run; F4 fit re-run (b=0.2068,a=14.76);
      Belady table checked at 69 notes:127-138; F5 byte sizes re-derived. τ=2.055 (not 1.95); 472.6 MB/tok (not 452).
- [x] T04 Write `FACTS.md` (verified numbers + dead list) and commit.
- [x] T05 W0b speed model: 3 redundant math helpers build `model/speed_model.py`. The coordinator re-runs it and
      checks the R2 calibration (12.19 ±5%, 69 sweep, D30/D23 nulls). Sabotage: perturb one input and confirm
      the calibration check fails.
      DONE: 3/3 PASS independently (a: 4.79%/LOO 6.17%; b: 4.63/5.45; c: 3.61/3.89). Adopted c as model/speed_model.py;
      coordinator re-ran PASS + sabotage FAIL (21.6%). Added model/frame.py (overlap/SSD-rate/f lever frame).
- [x] P0 SSD duty cycle at 10.7 GB (lever h, R of FACTS §Frame). Analyzer `bench/ssd_duty.py` DONE + tested on the
      truncated prefill trace wt-stream-sampled-io/.../1-preview4800.slots.jsonl (busy 82.6%, 4.66 GB/s while busy,
      concurrency 4.9). Sabotage: shift → concurrency 15.4; drop → 2.37 GB/s, so both are detected. LIVE trace
      `bench/p0_trace.sh` (BASE + TRACE arms, assert_config) runs in the W1→W1b gap, when no keeper holds memory.
- [x] T06 `LENSES.md` + W1 jobs (lens × stance). Launch. — DONE: W1/W1b lenses (work/w1, w1b).
      IN PROGRESS: keeper mode; 7 done by one keeper, the remaining 218 split prioritised over 3 keepers (hy4k-w1a/b/c).
- [x] T07 Dedup W1 → `IDEAS.md` (unique IDs, merged sources, dead-list collisions dropped with reason). — DONE: work/w1c/IDEAS.md (23 ideas).
- [x] T08 W2 kill jobs (3 per idea). Launch. — DONE: work/w2 (69 verdicts).
- [x] T09 Coordinator adjudicates kills → `SURVIVORS.md`. — DONE: W2 tally: only I13/I21 partial; then C1 simulator + rounds R2–R5 (assign/R2–R5.md, work/r2–r5).
- [x] T10 W3 proof jobs per survivor (sandboxed math, ≤4 concurrent). Launch. — DONE: superseded by R2–R5 oracle/simulator rounds.
- [x] T11 Coordinator re-runs every W3 script + sabotage, then records verdicts. — DONE: coordinator re-checked gates: 739.5/451.1/361.7 reproduced across r2-d, r3-b, r4-c2, r5-a2.
- [x] T12 W4 stack forecast in the speed model, with a low/high band. — DONE: work/r4/r4-b.md stack 12.88–15.20.
- [x] T13 `PLAN-BEST-EXACT.md` written (NO-GO for 2x; best exact 12.9–15.2); user CONFIRMED 2026-11-21 (start S1; Python repack OK; in-place OK). Was: `PLAN-2X.md` + GO/NO-GO (R7). Report to the user. No implementation without the user's confirmation.
- [ ] T14 Stage 1 → spec `../74-expert-major-layout` (Sonnet implements).
- [ ] T15 Stage 2 resbias (only if T14 passes its pilot gate).
- [ ] T16 Stage 3 I21 stop-on-non-chain (proof first).
