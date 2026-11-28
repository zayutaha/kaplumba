# Plan

## Architecture and data flow

Read the T5 cache-policy diff and fixture from its exact candidate commit, then compare the policy's inputs to the original and final T2 cache lifecycle traces. No model/runtime calls occur.

```text
T5 source conditions + fixture topology
              ↓ compare
baseline/T6 lifecycle events and counters
              ↓
trigger reached? → bounded next test or no-go
```

## File/module touchpoints

- Splash candidate `/tmp/inkling-prefix-state-t5`, commit `93e543a`: `runtime/engine/Cache.cpp` and `dev/tests/engine/engine_cache_test.cpp`.
- `spec/inkling-prefix-state-diagnosis/evidence/t2/lifecycle.jsonl`: complete final replay, which had reusable state.
- `spec/inkling-prefix-state-diagnosis/t2_worker_report.md`: earlier safe replay with `lost_state` after state reclaim.
- `spec/inkling-prefix-state-retention/implementation_notes.md`: T5 implementation and T6 rejection.
- `spec/inkling-prefix-state-retention/tasks.md`: fixture proof and failed live gate.

## Sequencing

1. T1: read-only Luna audit and report.
2. Coordinator reviews report, records result, and decides whether a new implementation task is justified. Any code change requires a separate spec first.

## Risks and fallbacks

- Existing traces may not include enough ownership/lease details to replay the T5 predicate. If so, do not guess; specify the minimal bounded diagnostic field needed.
- A unit fixture can prove the policy in a chosen topology without proving that topology occurs in Studio. Keep synthetic and live evidence separate.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–3 Compare source/policy with evidence | T1 |
| 4 Recommend test or no-go | T1 |
| 5 Read-only and no deployment | T1 |
