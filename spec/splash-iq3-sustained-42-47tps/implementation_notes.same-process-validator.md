# Handover — same-process trace validation

Worktree: `/private/tmp/kaplumba-trace-pair`, branch `work/iq3-trace-pair`,
based on `e454d222`.

`IQ3TraceValidate.validate(path)` still accepts legacy traces without a `pid`;
the returned `Result#pid` is the raw value from the begin marker (or `nil`).
`IQ3TraceValidate.validate_same_process(path_a, path_b)` validates both trace
containers, requires each begin-marker PID to be a positive JSON integer, and
returns a `SameProcessResult` with the common `pid` and both trace results.

CLI:

```text
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_trace_validate.rb --same-process TRACE_A TRACE_B
```

Paired success emits JSON with `same_process: true`, the common `pid`, and the
two validated trace summaries. PID mismatch or missing/invalid PID exits 1.
Legacy one-file/multi-file CLI output is unchanged.

## Verification

```text
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_trace_validate.rb
Syntax OK
ruby -c spec/splash-iq3-sustained-42-47tps/test/iq3_trace_validate_test.rb
Syntax OK
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_trace_validate_test.rb
12 runs, 114 assertions, 0 failures, 0 errors, 0 skips
ruby -e 'Dir["spec/splash-iq3-sustained-42-47tps/test/*_test.rb"].sort.each { |path| require File.expand_path(path) }'
66 runs, 443 assertions, 0 failures, 0 errors, 0 skips
```

The full suite emits existing `SPEC_DIR` constant redefinition warnings. It
passes. Fail-first sabotage replaced the PID comparison with a self-comparison;
the targeted mismatch test failed as required:

```text
IQ3TraceValidate::InvalidTrace expected but nothing was raised.
1 runs, 1 assertions, 1 failures, 0 errors, 0 skips
```

Restored the comparison and reran the focused and full suites successfully.

## Compatibility note

The current Splash `ExpertSlotTrace` begin header has no PID; `BoundedTrace`
headers do. Legacy single-file validation accepts the existing slot trace, but
same-process pairing with it is intentionally rejected until the trace writer
adds a PID or a shared run ID. No Splash source was changed here.
