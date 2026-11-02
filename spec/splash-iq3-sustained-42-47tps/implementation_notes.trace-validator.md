# T0.5 trace validator handover

- Branch/worktree: `work/iq3-trace-validate` at
  `/private/tmp/kaplumba-trace-validate`.
- Added `tools/iq3_trace_validate.rb`. It streams plain or gzip JSONL and
  validates Splash's existing `BoundedTrace` and `ExpertSlotTrace` records:
  first `begin`, final `end`, configured limit from 1 KiB through 4 GiB,
  uncompressed file bytes within that limit, supported end counters (`cycles`,
  `routes`, `predictions`, `events`) equal the number of intervening records,
  zero dropped records, and no truncation marker/flag. Empty, malformed,
  missing/duplicate marker, trailing record, count mismatch, conflicting count,
  invalid limit and bad gzip inputs fail with a path and reason.
- Real schema check against the committed paired capture passed:
  `decode.jsonl` 53 cycles; `tokens.jsonl` 53 events (52 token rows + one
  request-end row); `moe-routes.jsonl.gz` 23,760 routes; and
  `slot-events.jsonl.gz` 1,719,897 events. The large gzip files are streamed;
  the validator reports uncompressed byte counts because that is what the trace
  limit covers.
- Commands/results:
  `ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_trace_validate.rb`
  and the matching test file: both syntax checks passed.
  `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_trace_validate_test.rb`:
  7 runs, 70 assertions, 0 failures/errors. CLI validation of the four real
  traces returned `status=complete` for each.
- Fail-first: changed the reported-count equality guard to accept all counts.
  The targeted test failed at the deliberately mismatched trace with
  `IQ3TraceValidate::InvalidTrace expected but nothing was raised`. Restored the
  guard; full suite passed again (7 runs, 70 assertions).
- No model/GPU used. Scope limit: this validates individual trace-file
  completeness and counters. It does not prove cross-file token/cycle
  reconciliation, predictor recall, prompt coverage, or that a future live
  1,024-output capture fits; T0.5 capture orchestration must check those.
