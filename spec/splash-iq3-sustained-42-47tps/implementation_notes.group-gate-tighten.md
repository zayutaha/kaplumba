# T0.7d1 follow-up — strict cache-profile shape

Implemented in an isolated Kaplumba worktree based on coordinator HEAD
89ac00eb (no edits in the main worktree).

- The gate now accepts only L2 capacities 3,400, 3,500 and 3,584.
- Every run must declare exactly 48 L1 reservations, for blocks 0 through 47,
  with exactly 60 slots each. Missing, extra, duplicate, or wrong-sized
  reservations are rejected.
- Added tests for an unlisted L2 capacity, missing block 47, and a 59-slot
  reservation. The full valid fixture declares all 48 blocks.
- Focused test:
  ruby spec/splash-iq3-sustained-42-47tps/test/iq3_group_physical_gate_test.rb
  — 17 runs, 63 assertions, 0 failures/errors.
- Fail-first: disabling the L2-profile guard made
  test_rejects_unlisted_l2_profile fail with “ArgumentError expected but
  nothing was raised.” Disabling the block-coverage guard made
  test_rejects_missing_block_reservation fail with the same diagnostic.
  Restored both guards and reran the suite successfully.
- Syntax checks passed for the tool and test; git diff --check passed.
- No model or GPU used. This closes only the gate-tool implementation; running
  the gate on complete held-out traces remains pending.
