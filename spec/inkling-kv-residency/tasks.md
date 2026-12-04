# Tasks

- [x] T1. Implement retention policy in Cache, Engine and RuntimeResources and verify the engine/cache fixtures. Sabotage pruning once and restore it. Splash commit: `5766087`.
- [x] T2. Measure the live workload and exactness/speed gates. Record results before any Studio deployment. Screening failed the exact output gate for the older branch. Studio restored to its prior binary.
- [ ] T3. Screen the disk-window prototype with a longer restore-point history and the same binary on both arms. Record observed memory, exactness and timing. Continue to repeated measurements only if the initial screen clears the gates.
