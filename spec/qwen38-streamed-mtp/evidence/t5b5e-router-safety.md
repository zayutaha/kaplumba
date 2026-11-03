# T5b5e — router failure safety

Date: 2026-10-24. Source worktree: `.worktrees/qwen38`; target directory:
`.worktrees/qwen38-target`. No checkpoint was loaded for the focused tests.

## Behavior

- Serial and batched `qwen38_moe_topk` scan every FP16 logit for finiteness
  before softmax or any top-k ID is used to index logits. An invalid row writes
  `u32::MAX` to every selected ID, zeroes every selected weight and returns.
- Existing checked slot maps bounds-check the sentinel and set the route-miss
  bit; they do not index the expert-to-slot map with it.
- CLI `ensure_cached_experts` validates all route-trace IDs against the model's
  expert count before disk reads, tracker updates or cache changes. A sentinel
  or ID 512 is an explicit numerical/router error, not a cache miss.

## Verification

Commands, run directly:

```bash
CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
  cargo test -p kaplumba-engine --test qwen38_moe_metal
CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
  cargo test -p kaplumba-cli router_id_validation_tests
```

Results: Metal suite 5/5; CLI validator 2/2. Existing finite/tie tests preserve
IDs/weights. Added tests cover serial NaN, +Inf, -Inf and all -Inf; a later
batched row corrupted by NaN, +Inf or -Inf; sentinel IDs, zero weights, checked
slot-map miss status/sentinel slots; and valid ID 511 versus invalid 512 and
`u32::MAX` before the expert-I/O boundary. The full GDN component suite also
passed 11/11 after the router changes.

Active guard mutation: changed the host `id >= expert_count` check to `if false`.
`cargo test -p kaplumba-cli router_id_validation_tests` failed specifically in
`rejects_sentinel_or_out_of_range_id_before_expert_io` with
`invalid route must be rejected`; restoring the guard returned the suite to
2/2. The failed mutation run is a coverage control, not a product failure.

No claim is made about the root cause of earlier layer-2 non-finite values,
full-chunk correctness, model quality equivalence, memory, or performance.
