# Tasks

- [ ] T0-B2a — Add exact-count chat-template prompt construction and the complete decode/prefill matrix. Files: `spec/inkling-performance/bench/bench.rb`. Verify dry-run emits all 21 cases and each prefill count is checked before measurement.
- [ ] T0-B2b — Add robust result/TTFT parsing and JSONL output for the direct llama.cpp response shapes. Files: same. Verify fixtures cover each category and malformed/missing fields fail with a useful error.
- [ ] T0-B2c — Update README and run all offline checks. Files: `spec/inkling-performance/bench/README.md`, this handover. No network or model access.

Leave changes uncommitted and report changed paths and check results.
