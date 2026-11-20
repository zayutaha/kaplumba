# 73 tasks (mark [x] with commit hash; coordinator only — helpers never edit this file)

- [x] T01 Tooling: `bin/hy4pool.py`, `bin/math.sb`, `WORKER-RULES.md`. Test: a 2-job dry run (1 read, 1 math). The math
      job must fail to write outside its dir (sabotage: write to the repo root, which must be denied), and the report must be extracted.
      DONE: t01-r report extracted with correct path:line (69 notes:18,23,40 verified); t01-m write to repo root
      "operation not permitted", make blocked, result.txt written in job dir.
- [ ] T02 W0 assignments `assign/W0.md` (F1–F10) + jobs `work/w0/jobs.jsonl` (3 redundant per question). Launch.
- [ ] T03 Coordinator verifies W0: resolve disagreements by reading the cited source and spot-check ≥2 numbers per question.
- [ ] T04 Write `FACTS.md` (verified numbers + dead list) and commit.
- [ ] T05 W0b speed model: 3 redundant math helpers build `model/speed_model.py`. The coordinator re-runs it and
      checks the R2 calibration (12.19 ±5%, 69 sweep, D30/D23 nulls). Sabotage: perturb one input and confirm
      the calibration check fails.
- [ ] T06 `LENSES.md` + W1 jobs (lens × stance). Launch.
- [ ] T07 Dedup W1 → `IDEAS.md` (unique IDs, merged sources, dead-list collisions dropped with reason).
- [ ] T08 W2 kill jobs (3 per idea). Launch.
- [ ] T09 Coordinator adjudicates kills → `SURVIVORS.md`.
- [ ] T10 W3 proof jobs per survivor (sandboxed math, ≤4 concurrent). Launch.
- [ ] T11 Coordinator re-runs every W3 script + sabotage, then records verdicts.
- [ ] T12 W4 stack forecast in the speed model, with a low/high band.
- [ ] T13 `PLAN-2X.md` + GO/NO-GO (R7). Report to the user. No implementation without the user's confirmation.
- [ ] T14+ Per-stage sub-specs and Sonnet implementation (added after T13).
