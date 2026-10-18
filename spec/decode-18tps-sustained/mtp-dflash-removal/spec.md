# MTP and DFlash code removal

## Goal

Remove MTP and DFlash implementations and product controls from Kaplumba while preserving the historical specification records. Keep unrelated drafter modes such as DSpark, EAGLE-3, and n-gram where their code is independent. Legacy saved settings must not silently reactivate either removed mode.

## Non-goals / restrictions

- Do not delete, rewrite, or rename existing specification folders or their evidence.
- Do not remove unrelated drafter modes, generic model loading, or shared kernels still used by normal inference or retained modes.
- Do not change model quality, KV representation, or the ordinary decode path.
- Do not modify untracked `scratch/` or evidence artifacts outside this task folder.
- Do not leave an automatic mode that can select MTP or DFlash after this removal.
- Do not change production encoder behavior to hide an unrelated test timing issue; only the existing test watchdog may be adjusted if Metal initialization is proven to exceed its deadline.

## Requirements

1. Remove the native Rust MTP and DFlash modules, their model integration hooks, and kernels used exclusively by those implementations.
2. Remove MTP/DFlash-specific tests, examples, and product-facing training, export, model-picker, chat, memory, and download controls. Preserve adjacent support for unrelated modes.
3. Normalize legacy MTP/DFlash preferences to `off`; reject or safely ignore runtime metadata that reports a removed mode. Automatic selection must not reach either removed implementation.
4. Keep all existing specs and historical evidence intact.
5. Keep Rust workspace and web UI builds passing, and run the relevant remaining unit/integration suites. Add focused checks for legacy preference handling and prove those checks fail under a deliberate regression before restoring the implementation.

## Acceptance criteria

- No MTP/DFlash implementation or mode-selection references remain in active product source. Historical specs, changelogs, and immutable patch records may retain their descriptions.
- No engine or kernel tests/examples dedicated to the removed implementations remain.
- Legacy persisted values cannot select either removed mode.
- `cargo check --workspace`, applicable Rust tests, and the web UI typecheck/lint/test/build gates pass.
- Existing specification directories and evidence remain unchanged.

## Open questions

- None. Scope follows the user's request: remove MTP and DFlash code, preserve specs, and retain unrelated drafter modes and user work.
