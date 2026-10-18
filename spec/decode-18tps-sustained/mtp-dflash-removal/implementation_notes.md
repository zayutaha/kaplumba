# Implementation notes

- 2026-10-18: Removed the native `mtp`, `dflash`, `drafter`, and `drafter_model` module files and their `lib.rs` exports. Removed target-model MTP embedding/cache accessors, DFlash tap capture and scratch, and the batched verify head and row buffers. Removed `GpuKvView`/`SharedKvViews` and generation tracking, which had no remaining callers outside the deleted native MTP path.
- Verification: `cargo check -p kaplumba-engine --lib` passed. `cargo test -p kaplumba-engine --lib` passed 136 tests, with 2 ignored model-dependent tests, in 39.48 seconds.
- `rustfmt` must be invoked with `--edition 2024 --config skip_children=true` for changed source files. Default rustfmt parsing reported pre-existing let-chain syntax errors because it resolved child modules using the wrong edition; no files were changed by that failed invocation.
- Engine integration tests that import the removed modules are scheduled for T3 cleanup. The crate library tests are independent and passed.
