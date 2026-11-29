# Tasks

- [ ] R1 — Verify the route trace, request ranges, byte ledger and existing tests. Read-only paths: `spec/inkling-joint-performance/evidence/live-route-trace-20261130/`, `replay_routes.rb`, its tests and `feasibility.md`. Test: rerun `ruby spec/inkling-joint-performance/test_replay_routes.rb` and full-trace replay; record sequence range and test result.
- [ ] R2 — Compare deployable past-only LRU, per-layer quota and popularity-pin policies at ≤3.3 GB. Files: research report and, only if needed, a standalone Ruby analysis under this spec. Test every new calculation against a tiny hand-worked trace; if code is added, sabotage its hit/eviction branch and require a diagnostic test failure, restore and rerun.
- [ ] R3 — Bound decode packed-miss traffic against existing measured disk and cycle timings. Files: `research.md`. Test: independently recompute unit conversions and record which terms are measured vs derived.
- [ ] R4 — Write a go/no-go recommendation, missing measurements and exact prototype/fail-first gates. File: `research.md`. Test: verify every recommendation cites a reproducible trace range or source path and does not present replay as a measured speed result.
