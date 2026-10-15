# Residency audit (2026-10-15)

## Follow-up correction: wrong queue selected

Static inspection after the user's 14.29 tok/s transcript found:

- `weights.rs:424`: T4b calls `set.attach_to_queue(self.context.queue())` on the loader/arena context.
- `model.rs:3845`: `finish_construction` creates a distinct `forward_queue` via `device.new_command_queue()`; residency creation at lines 3849–3859 never passes that queue to the set.
- `chat.rs:422` obtains `self.model.forward_queue()` for pipelined decode. Registering the loader queue does not attach the set to this inference queue.
- `model.rs:3854` and `:3857` discard residency creation errors with `.ok()`. T4b returns an error at the builder boundary, but the model constructor does not propagate it.
- `test_residency_set.rs` asserts only one registered allocation. It neither identifies the inference queue nor observes the successful `addResidencySet:` call. The prior `return false` sabotage checks failure propagation in the builder only; the environment-controlled unconditional panic in this test is not an attachment coverage check.
- `ResidencySet::Drop` releases its own set handle but has no matching queue removal. Ownership/detachment must be designed and tested before retaining queue registration as a completed fix; no leak measurement has been performed here.

The earlier statement that this repair registered the production decode queue was incorrect. `requestResidency` was already called before T4b, and the user's mlock log reports all eligible pages locked; no causal connection from the wrong queue to the measured 14.29 tok/s is established. No code was modified and no tests/model runs were executed during this follow-up audit. T4d is planned; T4c remains unmeasured.

## T4d implementation and tests

- `WeightArena::create_residency_set[_with]` and `TextWeights::create_residency_set[_excluding]` now require an explicit command queue. `TextModel::finish_construction` supplies its actual `forward_queue`, distinct from the loader queue.
- `ResidencyRegistration` owns both `ResidencySet` and the queue. The set itself does not own its queue, avoiding a queue→set→queue retain cycle. Explicit detach is idempotent; registration `Drop` removes the set before releasing either handle. Metal's documented removal semantics preserve residency on committed/scheduled command buffers.
- Kept residency optional at model load; failures now print a warning instead of being discarded by `.ok()`.
- Focused test uses two distinct queues, verifies queue selection, explicit idempotent detach, automatic drop, and queue separation. Wrong-queue sabotage failed with `assertion failed: registration.is_attached_to_queue(&inference_queue)`; omission sabotage failed with `sabotage: skipped queue registration`; both were reverted. Final run passed 1/1.
- `cargo test -p kaplumba-engine --lib`: 148 passed, 2 ignored. `cargo test --workspace --no-run`: passed. Full workspace runtime was not resumed at the user's request to stop `dflash_golden`.
- Host status was 1.8 GiB top-unused and 2005 MiB swap. No model benchmark attempted because this is below the 14 GiB gate. Throughput effect remains unknown; T4c is pending.

## Static finding

- `crates/engine/src/weights.rs::WeightArena::create_residency_set_with` added arena and zero-copy weight buffers to an `MTLResidencySet`, committed it, and called `request_residency`, but did not attach it to the `MetalContext` command queue.
- Commit `27b435d` removed `ResidencySet::attach_to_queue` from `crates/engine/src/metal.rs` while `crates/engine/tests/test_residency_set.rs` still called it. Initial `cargo test --workspace --no-run` failed to compile with `no method named attach_to_queue`.
- Restored `attach_to_queue`, made it return false for unavailable set, invoked it from `create_residency_set_with`, and return `ResidencySetUnavailable` if attachment fails. The integration test now builds a small real `WeightArena`, allocates one segment and calls production `create_residency_set`; it asserts one registered allocation.
- Validation: `cargo test -p kaplumba-engine --test test_residency_set -- --nocapture` passed 1/1 after repair. Temporary sabotage making `attach_to_queue` return false caused the same test to fail with `failed to create and attach weight residency set: Metal(ResidencySetUnavailable("failed to attach weight residency set to command queue"))`; sabotage was reverted and test passed again.
- `cargo test -p kaplumba-engine --lib` passed 148, 0 failed, 2 ignored after the implementation. `cargo test --workspace --no-run` passed before production call was added; the focused integration test recompiled the final library and test after the call.

## Performance status

No model throughput or footprint comparison yet. At implementation start `scripts/gpuq status` reported 1.5 GiB top-unused and 1000 MiB swap, below the ~14 GiB model-load threshold in `AGENTS.md`. Queue attachment repairs the missing residency registration path, but performance benefit remains unmeasured. T4c requires controlled on/off multi-turn A/B when memory is safe.
