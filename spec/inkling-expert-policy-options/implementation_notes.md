# Implementation notes

Research-only task. No runtime code, live service, GPU, or model process is authorized. The live capture is from a brief user-approved idle window, with the original engine restored afterward; see the parent spec's evidence and implementation notes.

## Worker handover

- Use a separate Git worktree and `CARGO_TARGET_DIR` as required by repository policy. No concurrent edits to the parent spec or its evidence.
- Do not run any model or GPU benchmark. Preserve the distinction between observed route misses, replayed cache misses, packed-byte proxies and actual read completion timing.
- Worker must not commit. Coordinator reviews the report, merges task status and commits.

## R1 completed

- Captured trace has one store and 10,258 contiguous route records, sequences 1–10,258; the full 20 GB diagnostic replay parsed all records. Request intervals are in the capture README.
- `ruby spec/inkling-joint-performance/test_replay_routes.rb`: 6 tests, 26 assertions, all pass.
- Ledger contains 24 blocks, 128 experts each, 9,523,298,304 packed B and 9,735,634,944 prepared B total. The prepared-size sum is not the active physical memory.

## Offline expert policy comparison (2026-11-30)

- Work stayed in this worktree; no model/GPU or live service actions and no product files changed.
- Added standalone Ruby `policy_replay.rb` and `test_policy_replay.rb`. The worker runtime reported that `Array#filter_map` and `String#delete_prefix` were unavailable; the analysis uses compatible `each_with_object` and `sub` methods. The coordinator's Ruby 4.0.10 supports both APIs.
- Full trace store 1 validated through seq 10,258. Existing route tests: `ruby spec/inkling-joint-performance/test_replay_routes.rb` → 6 runs / 26 assertions pass. New tests → 5 runs / 17 assertions pass. Full trace command: `ruby spec/inkling-joint-performance/replay_routes.rb --budget 20000000000 --store 1 < spec/inkling-joint-performance/evidence/live-route-trace-20261130/routes.log`.
- Pin + LRU comparison trains on decode seq1105–5198, selects 1,731,207,168 B pins, and scores follow-up decode seq5245–10258. Result: 8,447 misses, 26,547,098,112 packed-byte proxy, 53,468 pinned accesses, initial pin load 145,276,416 packed B; dynamic budget 1,568,792,832 B. Matches coordinator's independent 26.54 GB result.
- Other scored policies: equal per-block 137.5 MB partitions: 11,606 misses / 38,453,584,896 B and 411 infeasible stages; 3.299 GB static pins only: 9,191 / 29,758,689,792 B.
- The report `research.md` separates measured fixture data from derived byte-rate screening and caveats that route misses are not physical I/O or exposed latency. Whole-stack cap is not demonstrated because replay counts prepared slots but not staging or mapped source pages.
- Fail-first verification: copied clean script to `/tmp/policy_replay-final.clean`, changed per-block hit lookup to always miss, ran test and observed a diagnostic `ArgumentError: per-block stage cannot fit` in the hot-slot retention test, restored clean source, reran all 5 tests successfully.
- Exact reproduction commands and go/no-go are in `research.md`.
- Per assignment, no commit was created; coordinator owns any later task-status commit/merge.

## Coordinator verification

- Reran `ruby spec/inkling-joint-performance/test_replay_routes.rb` (6/26), `ruby spec/inkling-expert-policy-options/test_policy_replay.rb` (5/17), the 3.3 GB policy analysis and the 20 GB full-trace replay through sequence 10,258 in the main checkout. All passed. No model/GPU run or live-service action.
- The first `cxjob` launch was refused because the required worktree-root `WORKER-RULES.md` was missing. After adding it, the agy worker failed before starting with quota error 429. The repository-approved subagent fallback completed the research; its only files were this spec's research/report artifacts, with no product edits or commit.
