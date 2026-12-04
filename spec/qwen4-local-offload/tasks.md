# Tasks

- [x] T1. Download and verify both pinned shards outside the repository. Aria2 reported successful SHA-256 verification on both files.
- [x] T2. Provide a guarded llama.cpp launcher. Verify executable flags and guard behavior without loading the model.
- [x] T2b. Add a streamed response probe for TTFT, server timings and greedy token IDs.

- [ ] T3. Run a cold request under 12 GB, measure and tune prefill and decode, and check greedy output.
- [ ] T4. Validate the oMLX memory path and add a passing profile if supported.
