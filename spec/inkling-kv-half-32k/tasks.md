# Tasks
- [x] T0 Interview + spec (coordinator).
- [x] T1 Baseline at 32k decode (3 interleaved reps each, evidence/t1-baseline.out). base2 (Studio): active KV 1,314 MiB (no spread), allocated 1,332 MiB, footprint 13,371 MiB, r1 TTFT 59.1 s, decode 65.9 tok/s (65.8-71.2), follow-up TTFT 0.69 s, branch-back TTFT 0.29 s. base1: active 1,300, allocated 1,475 (!), footprint 13,469. Pages at decode: 38 full + 982 slim. TARGET <= 657 MiB active. Greedy output not repeatable under verify-rows auto; quality gate uses verify-rows all.
- [ ] T2 Job A (agy): productionize candidate A in kvhalf-a; tests with sabotage; build; deliver binary path + A/B plan in ~/.kaplumba/work/kvhalf-a/JOB-A-REPORT.md.
- [ ] T3 Job B (agy): research.md with R2 byte budget, R3 feasibility, ranked R5 candidates.
- [ ] T4 A/B candidate A vs baseline at 32k (coordinator).
- [ ] T5 Choose next candidate from T3; amend plan; dispatch.
- [ ] T6 Final acceptance or infeasibility report.
