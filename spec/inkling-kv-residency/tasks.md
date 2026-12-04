# Tasks

- [x] T1. Implement retention policy in Cache, Engine and RuntimeResources and verify the engine/cache fixtures. Sabotage pruning once and restore it. Splash commit: `5766087`.
- [x] T2. Measure the live workload and exactness/speed gates. Record results before any Studio deployment. Screening failed the exact output gate for the older branch. Studio restored to its prior binary.
- [x] T3. Screen the disk-window prototype with a longer restore-point history and the same binary on both arms. Record observed memory, exactness and timing. Continue to repeated measurements only if the initial screen clears the gates.
- [x] T4. Port the lossless disk-window experiment to the current protocol-17 production source as a default-off candidate in an isolated worktree. Build and run native cache, state, and restore tests. Splash commit: `d8d9dfc`.
- [x] T5. Compare the port with its switch off and on using the restore-point-heavy 18k workload. Require exact IDs and repeated memory, TTFT, prefill and decode measurements. Memory and token gates passed. The strict timing gate did not clear. Kept the candidate off in Studio.
