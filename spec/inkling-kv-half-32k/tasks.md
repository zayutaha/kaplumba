# Tasks
- [x] T0 Interview + spec (coordinator).
- [x] T1 Baseline at 32k decode (3 interleaved reps each, evidence/t1-baseline.out). base2 (Studio): active KV 1,314 MiB (no spread), allocated 1,332 MiB, footprint 13,371 MiB, r1 TTFT 59.1 s, decode 65.9 tok/s (65.8-71.2), follow-up TTFT 0.69 s, branch-back TTFT 0.29 s. base1: active 1,300, allocated 1,475 (!), footprint 13,469. Pages at decode: 38 full + 982 slim. TARGET <= 657 MiB active. Greedy output not repeatable under verify-rows auto; quality gate uses verify-rows all.
- [ ] T2 Job A (agy): productionize candidate A in kvhalf-a; tests with sabotage; build; deliver binary path + A/B plan in ~/.kaplumba/work/kvhalf-a/JOB-A-REPORT.md.
- [x] T3 Job B (agy, cxjob kvhalf-b STATUS OK): research.md. R2 reconciles 1,314 MiB exactly (global 1,021 / window 160 / open 10 / passed-full 20-25 / extent slack 98-104). R3 verdict: 50% NOT reachable exactly without speed loss (global K/V 77.7% of active, dense reads every token; best lossless codec -21% at 2.07x slower tile read; SSD 2.4-8x too slow). Best exact: A+B ~1,204-1,224 MiB cold (-7 to -8%), ~1,208 MiB multi-turn (-24% vs 1,584). Coordinator spot-checked KvPool.cpp:379-390 extent billing, server.log extent 18, profile-16k.log:57 global attention 4.889 ms (8.7%).
- [ ] T4 A/B candidate A vs baseline at 32k (coordinator).
- [ ] T5 Choose next candidate from T3; amend plan; dispatch.
- [ ] T5a USER DECISION needed: 50% infeasible under current restrictions (see research.md R3). Options put to user.
- [ ] T6 Final acceptance or infeasibility report.
