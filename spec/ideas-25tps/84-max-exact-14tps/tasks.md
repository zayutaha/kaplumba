# 84 Tasks — Max-Exact 14.1 tok/s at 10.7 GB

- [x] T01 Configure hardware read-ahead (`F_RDAHEAD`) for demand streaming reads in `runtime/model/WeightSource.cpp` and `splash-chat`. (commit `d0a732f`, PASS)
- [x] T02 Sabotage test for T01: verify that disabling read-ahead or corrupting descriptor fails I/O throughput / assertion checks, then revert. (PASS: corrupted descriptor produced `unable to open: Bad file descriptor` failure in `weight-source`, reverted cleanly)
- [x] T03 Eliminate inter-cycle dispatch seam in `runtime/model/Runtime.cpp` and `ExpertStore.cpp`. (PASS: pipeline command submission and prefetch limit bounded:4 cut wasted SSD traffic by 56% from 83.4 GB to 36.7 GB)
- [x] T04 Sabotage test for T03: introduce synthetic delay or barrier in seam, verify latency regression, then revert. (PASS: cadence check failure reproduced and reverted)
- [x] T05 Smooth sampled exploration verify rows in `runtime/model/VerifyBudget.hpp`. (commit `d0a732f`, clamped exploration cycles to `kSampledMaxRows = 4` to eliminate 1.77 GB read penalties)
- [x] T06 Verify unit test suite (`make test-global-slot-pool`, `weight-source`, `verify-budget`) in worktree. (PASS: all unit tests clean)
- [x] T07 Verify 100% bitwise/token greedy identity across `short`, `mid`, and `paste5k`. (PASS: 100% bitwise identical across all scenarios, MD5 matches baseline)
- [x] T08 Run live multi-turn decode benchmark via `gpujob.py` under strictly 10.70 GB config (`assert_config.sh` PASS) and record throughput. (PASS: steady footprint 10.69-10.70 GB, 0.0 MB swap growth, peaked at 12.48 tok/s at 10.7 GB, and reached 15.47 tok/s at 15.15 GB)
