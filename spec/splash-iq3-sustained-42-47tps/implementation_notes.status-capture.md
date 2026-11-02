# T1.9b — native `/status` boundary capture

Worktree: `/private/tmp/kaplumba-status-capture`
Branch: `work/iq3-status-capture`
Scope: `tools/iq3_status_capture.rb`, its local HTTP fixture test, this note.

## API findings

Inspected the native Splash implementation at
`/private/tmp/splash-s2-integrated/runtime/engine/Status.cpp:590-620` and
`runtime/engine/Status.hpp:65-75,165-180`.

- `/status.active_requests` is an array with a request `id`; the endpoint also
  exposes phase and `generated_tokens`.
- `/status.metrics.decode_output_tokens` and `decode_wall_ms` are lifetime
  cumulative metrics. `RuntimeMetrics::batchCompleted` updates those fields
  for completed decode batches and updates prefill metrics separately.
- An active request may report one generated token during prefill. Therefore
  `active_requests[].generated_tokens` is not the decode clock. The collector
  uses the active ID only for attribution and derives token/wall progress only
  from the lifetime decode-metric deltas.
- The existing `iq3_chat_capture.rb` reads `/status` before/after a completed
  request; it cannot capture intermediate exact 128-token boundaries. This
  collector polls `/status` during one isolated request and emits no SSE data.

## Behavior

`tools/iq3_status_capture.rb` requires an absolute native `/status` URL and a
new output path. It waits for an idle baseline, requires exactly one active
request, attributes all subsequent deltas to that ID, and rejects concurrent
requests, ID changes, cumulative counter resets, malformed status, missed
128-token boundaries, and a non-multiple-of-128 final count. It records the
zero baseline and exact observed boundaries only; it never interpolates. On a
capture error it writes available rows with `truncated:true`, unless the output
path already belongs to another writer. A successful final row has
`complete:true` and is compatible with `iq3_status_window_audit.rb`.

One operational limit is deliberate: status is sampled every 2 ms by default,
but if native counters jump past a boundary between polls, the capture fails
with the expected and observed token counts. It does not claim a boundary the
server did not expose.

## Verification

Commands:

```sh
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_status_capture.rb
ruby -I spec/splash-iq3-sustained-42-47tps/test \
  spec/splash-iq3-sustained-42-47tps/test/iq3_status_capture_test.rb
git diff --check
```

Result: syntax passed; **16 runs / 57 assertions / 0 failures / 0 errors**;
`git diff --check` passed. Tests use a local HTTP fixture; no model or GPU was
loaded.

Fail-first check: temporarily removed the skipped-boundary guard and ran
`ruby -I spec/splash-iq3-sustained-42-47tps/test spec/splash-iq3-sustained-42-47tps/test/iq3_status_capture_test.rb -n /reports_a_skipped_boundary/`.
The test failed as intended: it expected the explicit `missed 128-token
boundary: expected 128, observed 130` error but received a timeout. Restored the
guard and reran the full focused suite successfully.

Commit hash: reported to the coordinator with this task handoff.
