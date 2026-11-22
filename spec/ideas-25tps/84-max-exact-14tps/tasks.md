# 84 Tasks — Max-Exact 14 tok/s at 10.7 GB

- [ ] T01 Implement expert-major emission order ($k$-contiguous) in `runtime/model/ExpertStore.cpp`.
- [ ] T02 Sabotage test for T01: verify that scrambled offsets or corrupted $z$-indices fail read assertions, then revert.
- [ ] T03 Clamp sampled exploration verify rows in `runtime/model/VerifyBudget.hpp` and `Runtime.cpp`.
- [ ] T04 Sabotage test for T03: force exploration to exceed `kSampledMaxRows`, verify guard trips, then revert.
- [ ] T05 Refine victim tie-breaking in `runtime/model/GlobalSlotPool.hpp`.
- [ ] T06 Verify unit test suite (`make test` or targeted tests) in worktree.
- [ ] T07 Verify 100% bitwise/token greedy identity across `short`, `mid`, and `paste5k`.
- [ ] T08 Run live multi-turn decode benchmark via `gpujob.py` under strictly 10.70 GB config (`assert_config.sh` PASS) and record throughput.
