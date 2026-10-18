# Technical plan

## Architecture and data flow

The Rust engine contains standalone native MTP and DFlash modules. DFlash also adds attention, element, linear, and target-model helper paths. The chat UI separately represents speculative modes in saved configuration, load requests, model settings, memory estimates, download presentation, training/export flows, and localized labels. Remove those MTP/DFlash-specific paths while keeping shared inference primitives and other drafter kinds.

Legacy preferences are read through shared mode normalizers. Change the normalization boundary so old MTP/DFlash values become `off`, and ensure automatic selection cannot send those removed mode values to the backend. Runtime status for removed modes must not re-enable UI controls.

## File/module touchpoints

- `crates/engine/src/{lib.rs,model.rs}`: remove module exports and target hooks added for MTP/DFlash.
- `crates/engine/src/{mtp.rs,dflash.rs,drafter.rs,drafter_model.rs}`: remove standalone implementations; retain `drafter*` code only if it has independent callers after MTP removal.
- `crates/kernels/src/{attention.rs,attention.metal,elements.rs,elements.metal,linear.rs,linear.metal,affine.rs,affine.metal}`: remove MTP/DFlash-only operations and pipelines, preserving shared affine/EXL3 paths with live callers.
- `crates/engine/{tests,examples}` and `crates/kernels/tests`: remove tests/examples used only by removed implementations; retain general kernel tests.
- `web/chat-ui/src`: remove mode choices, mode-specific UI, persistence/migration, memory accounting, training/export branches, download handling, and locale strings; keep unrelated mode support.
- `spec/decode-18tps-sustained/mtp-dflash-removal/`: this removal's specification, task checklist, and running notes. All prior spec folders stay untouched.

## Interfaces and persisted data

No MTP/DFlash selection is exposed or sent by the UI after removal. Old persisted mode values normalize to `off`. Generic `auto` may choose only retained modes. Unrecognized server metadata is treated as unavailable and cannot surface removed-mode controls.

## Sequencing and dependencies

1. Remove standalone native engine modules and their exclusive model hooks; compile and run focused non-GPU tests.
2. Remove DFlash-only Metal interfaces and kernel entry points; run kernel tests and workspace checks.
3. Remove exclusive Rust tests/examples and unused drafter pieces; compile all remaining targets.
4. Remove UI mode paths and implement legacy preference normalization; run focused frontend tests, typecheck, lint, and build.
5. Search active product source for remaining MTP/DFlash references, inspect the diff for shared-path regressions, and run the complete feasible test suite.

## Risks and fallbacks

- `model.rs` and kernel modules contain shared code adjacent to DFlash/MTP helpers. Use call-site search and compile/test after each removal group; preserve methods with non-removed callers.
- Some UI state supports multiple backends with different mode vocabularies. Keep the remaining mode unions backend-aware and normalize removed persisted values before producing requests.
- GPU-dependent tests may require the model or Metal hardware. Run GPU model loads only through `scripts/gpuq try --`; classify exit 75 as busy and continue non-GPU checks.
- The existing encoder abandonment test starts a child Metal process with an 8-second watchdog. Three runs emitted no first phase marker before timeout; rerun the worker directly to distinguish Metal initialization time from a lifecycle regression. If direct worker succeeds, raise only the test watchdog enough to cover measured initialization, then rerun the complete kernel suite.

## Requirement-to-task mapping

- Requirement 1: T1 and T2.
- Requirement 2: T3 and T4.
- Requirement 3: T4.
- Requirement 4: all tasks preserve existing specs; T5 verifies no prior spec/evidence edits.
- Requirement 5: T1–T5.
