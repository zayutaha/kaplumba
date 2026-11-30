# Plan

## Architecture and data flow

The existing opt-in route tracing in isolated `runtime/model/ExpertStore.cpp` emits one record when a load round routes experts. Instrument the host-side `Impl::load`/`stage` boundary with a matching stage record. Capture monotonic timestamps around staging and reader completion, and the set of experts whose required pieces completed for that round. Keep diagnostics on stderr and swallow diagnostic-only formatting failures. The record measures host staging/read completion; it does not prove when the GPU consumes an expert.

## Touchpoints

- Isolated Splash `runtime/model/ExpertStore.cpp`: add a cached opt-in stage-trace switch and emit records after `stage` completes, using existing store ID and serial.
- Isolated Splash `dev/tests/engine/expert_store_test.mm`: extend the focused fixture to verify switch behavior, association, ranges and malformed/missing diagnostics.
- Repository `spec/inkling-joint-performance/`: after verification, record the source patch, test commands and evidence; keep the parent acceptance task open.

## Sequencing and risks

1. Build and commit this spec before touching source.
2. Create a fresh isolated source worktree from the known base and apply the reviewed route-trace patch. Do not edit the existing dirty probe worktree.
3. Implement stage diagnostics behind an environment switch; do not add waits or synchronization.
4. Run the existing synthetic fixture and focused trace checks, including fail-first sabotage.
5. Review that no live engine, gateway, or product files changed; archive patch and receipts.

Risk: a stage's synchronous read work can include already-running read-ahead pieces. Records must describe what this host round actually waited for and completed, without labeling unrelated read-ahead as consumed. If the current fixture cannot expose a stable association, stop and amend the plan before widening scope.

## Requirement-to-task mapping

| Requirement | Task |
| --- | --- |
| 1 stage records | T1 |
| 2 behavior unchanged/off by default | T1, T2 |
| 3 switch behavior | T2 |
| 4 fixture validation | T2 |
| 5 fail-first verification | T2 |
| 6 isolation and handover | T1, T2 |
