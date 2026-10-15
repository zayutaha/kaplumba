# Residency audit (2026-10-15)

## Static finding

- `crates/engine/src/weights.rs::WeightArena::create_residency_set_with` added arena and zero-copy weight buffers to an `MTLResidencySet`, committed it, and called `request_residency`, but did not attach it to the `MetalContext` command queue.
- Commit `27b435d` removed `ResidencySet::attach_to_queue` from `crates/engine/src/metal.rs` while `crates/engine/tests/test_residency_set.rs` still called it. Initial `cargo test --workspace --no-run` failed to compile with `no method named attach_to_queue`.
- Restored `attach_to_queue`, made it return false for unavailable set, invoked it from `create_residency_set_with`, and return `ResidencySetUnavailable` if attachment fails. The integration test now builds a small real `WeightArena`, allocates one segment and calls production `create_residency_set`; it asserts one registered allocation.
- Validation: `cargo test -p kaplumba-engine --test test_residency_set -- --nocapture` passed 1/1 after repair. Temporary sabotage making `attach_to_queue` return false caused the same test to fail with `failed to create and attach weight residency set: Metal(ResidencySetUnavailable("failed to attach weight residency set to command queue"))`; sabotage was reverted and test passed again.
- `cargo test -p kaplumba-engine --lib` passed 148, 0 failed, 2 ignored after the implementation. `cargo test --workspace --no-run` passed before production call was added; the focused integration test recompiled the final library and test after the call.

## Performance status

No model throughput or footprint comparison yet. At implementation start `scripts/gpuq status` reported 1.5 GiB top-unused and 1000 MiB swap, below the ~14 GiB model-load threshold in `AGENTS.md`. Queue attachment repairs the missing residency registration path, but performance benefit remains unmeasured. T4c requires controlled on/off multi-turn A/B when memory is safe.
