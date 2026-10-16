# Unsloth Studio chat frontend copy

## Goal

Replace Kaplumba's custom Yew chat surface with a stripped direct copy of the active Unsloth Studio React/TypeScript/Vite chat frontend at upstream commit `ec411c3f74495cabbe9236be9e1b6ad32d4960ba`. Preserve the copied dark interface, layout, styling, icons, typography, and retained chat interactions, change the product name and logo to Kaplumba, remove unrelated Studio features, and connect chat and sampling controls to Kaplumba's existing single-user Rust/Metal engine through the local Rust server.

## Non-goals and restrictions

- Do not recreate the layout from screenshots or port the UI to Yew/Rust. Copy the active upstream frontend source and prune it.
- Do not add remote model downloads, remote provider setup, training, projects, accounts, onboarding, tools, web search, RAG, attachments, images, audio, video, artifacts, desktop integration, or unrelated Studio routes. Model discovery and switching among locally stored models in `~/.kaplumba/models` is supported.
- Strictly single-user chat only: no accounts, profiles, user avatars, or user switching.
- Dark theme only. No theme selector or light theme.
- Replace only the product name/logo; retain upstream visual assets, fonts, icons, and styling used by retained chat unless an asset is exclusively for a removed feature.
- Keep the existing Rust/Metal inference engine and its single resident model at any given time. No Python product runtime, no second inference backend, no KV quantization, no quality-reducing sampling shortcuts, and no multi-user behavior.
- Do not persist a second full copy of transcripts in browser storage. Kaplumba's Rust chat store remains authoritative.
- Preserve upstream licensing/copyright notices for copied frontend files and record asset/dependency provenance. Do not represent upstream AGPL-3.0-only code as MIT. This requirement does not assert that the overall distribution licensing has been legally reviewed.
- Do not claim visual, behavior, or memory parity until the relevant differential checks have been run. Planned budgets below are acceptance targets, not measured results.

## Requirements

1. Pin and record the exact upstream commit and a manifest of source, asset, and dependency provenance. Identify the actual mounted chat/sidebar component tree; do not use unreferenced components as the source of truth.
2. Copy the retained active chat shell and its source styling into a standalone React/TypeScript/Vite frontend in this repository. Preserve upstream visual structure and behavior, with only these changes: remove excluded feature branches, replace product name/logo with Kaplumba, and add the Kaplumba API adapter.
3. Keep the app dark-only and retain the basic single-user chat shell, saved conversations, message composer, streamed assistant response, Markdown/code rendering, and source chat message actions (copy, edit, regenerate, stop, and branching where those actions are part of the retained source flow).
4. Retain the upstream sampling controls and system-prompt editor used by basic chat. Wire the top-header model selector to discover and switch local models stored in `~/.kaplumba/models` via server endpoints. Map settings to engine-supported values; report unsupported values rather than silently pretending they affect generation. Strip Tools, Retrieval, and permission modes from chat settings and composer. Strip Profile, Sandbox, Connections, Voice, Browser, Data, and Library tabs from the Settings dialog.
5. Use Kaplumba's Rust server as the only runtime/API origin. Establish the local session, obtain model status, read and mutate saved chats, stream real engine output, and propagate errors/cancellation. The shipped UI must not use a mock response path.
6. Keep Rust persistence authoritative and compatible with existing `~/.kaplumba/chats` records. Any additive schema change must be versioned, preserve exact token IDs and history, and recover atomically from interrupted writes.
7. Keep memory use bounded: lazy-load nonessential retained renderers, render only the active transcript, bound streaming/UI work queues, release subscriptions and observers on lifecycle changes, and avoid retaining hidden conversation trees or duplicate transcript caches.
8. Package the static Vite build into the existing Rust `--serve` binary behind the existing optional web feature. A running Node process is not required at runtime. Builds without web assets remain available.
9. Remove the Yew frontend and Trunk build path after the React frontend is packaged and its acceptance checks pass. Do not remove shared protocol/server behavior still in use.
10. Keep the binary and real app on the existing local URL. Browser smoke and development fixtures must be clearly test-only and must not be mistaken for real model output.

## Acceptance criteria

- The new frontend's source manifest names upstream commit `ec411c3f74495cabbe9236be9e1b6ad32d4960ba`, traces retained components to the active route, and identifies every intentional deletion, brand replacement, adapter change, and license notice.
- At fixed viewport, DPR, model status, and chat fixture, side-by-side screenshots of the pinned upstream dark chat and Kaplumba retained chat show the same retained layout, spacing, fonts, colors, icons, and interaction states. Differences are limited to Kaplumba branding and explicitly removed features. Store the screenshots and comparison notes under the spec evidence folder.
- Browser checks exercise new chat, select/reopen chat, edit/rename/delete as retained upstream supports, send multi-turn prompts, streamed output, stop, copy, edit, regenerate, sampling changes, system prompt, reload recovery, API errors, and narrow viewport behavior against the real Rust API or deterministic test fixture.
- A real two-turn conversation through `kaplumba --serve --model ...` produces context-dependent responses, proving the UI reaches the existing engine rather than a mock. Any model run follows `scripts/gpuq` and the repository's single-model rule.
- The static frontend is embedded and served by the Rust process at the advertised URL; no separate dev server or mock server is needed for ordinary use.
- Memory is measured against a clean-browser baseline and upstream full-app baseline using the same fixtures. Targets: stripped frontend JS heap after GC <= 96 MiB idle and <= 192 MiB with 1,000 chat summaries and a 1,000-message active transcript; browser renderer+worker physical footprint increase <= 384 MiB; Rust web-serving overhead versus the same engine CLI <= 64 MiB. Fifty conversation switches and twenty generation start/stop cycles must leave <= 8 MiB retained JS heap growth and <= 16 MiB server growth after cleanup. If any target is missed, record actual values and fix or explicitly amend this spec before claiming acceptance.
- The existing engine quality, exact token/history persistence, and single-model behavior are unchanged. Report any measurable TTFT or token-throughput regression; UI acceptance may not hide an engine regression.
- Tests that claim coverage of critical paths include a negative control: temporarily break the path, observe the relevant check fail with a diagnosable message, then restore it and record the result.
- `tasks.md` is fully complete with commit hashes; `implementation_notes.md` contains the source map, commands, measurements, divergences, and verification results.

## Open questions

None. Unspecified upstream extras (search, pin/archive, presets, import/export, prompt library, account/profile surfaces) are excluded unless needed by an accepted retained chat flow; any such dependency must be called out before implementation expands scope.
