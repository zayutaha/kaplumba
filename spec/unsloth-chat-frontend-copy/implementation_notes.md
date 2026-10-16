# Implementation notes

## Current status

Spec/plan were committed as `d05a091`. T1 source audit/capture: `d8b8481`. T2 Vite scaffold: `199c6e4`. T3 imported the pinned upstream tree at `d3e0270`; T4 then removed its broad feature tree and replaced the placeholder with a compact React app. This is a material divergence: runtime TSX/CSS are newly authored adaptations, not copied upstream components. See `evidence/implementation-screenshot.md`. Do not claim exact source-level or behavior parity.

## User decisions

- Retain basic text chat, saved chats, and sampling settings; dark theme only.
- Replace only Unsloth's name/logo with Kaplumba; otherwise copy the UI and functionality.
- Connect to Kaplumba's existing Rust/Metal engine; remove unrelated Studio features.
- Latest direction authorizes implementing the direct upstream React/TypeScript/Vite frontend instead of a Rust/Yew rewrite.

## Source inspection

- Checkout: `/tmp/unsloth-studio/studio/frontend`; upstream commit `ec411c3f74495cabbe9236be9e1b6ad32d4960ba`.
- `package.json` identifies React, TypeScript, Vite; this is not a Next.js app. Node is build-time only in the proposed packaged deployment.
- Active root mounts `AppSidebar`, `Navbar`, and `ChatPage` in `src/app/routes/__root.tsx`; actual sidebar is `src/components/app-sidebar.tsx`. `src/features/chat/thread-sidebar.tsx` is not imported by the active root and must not be treated as the actual sidebar.
- Retained source touchpoints are listed in `plan.md`. Upstream chat settings include numeric fields/tooltips and sampling semantics that differ from current Kaplumba defaults/limits; capability mapping remains an implementation task.
- Upstream frontend package declares AGPL-3.0-only. Workspace package metadata is MIT. Preserve source/license notices and do not relabel copied source.
- Existing Rust server exposes `/api/v1/session`, `/api/v1/status`, `/api/v1/stream`, and chat CRUD endpoints; Rust store uses `~/.kaplumba/chats`; `--serve` optionally embeds assets. This is the target integration boundary.

## Evidence limits

- Upstream `npm ci --ignore-scripts` succeeded; `npm run build` succeeded. Vite reports a 2,549.97 kB minified / 781.29 kB gzip chat chunk and 46 MB complete `dist/` tree. Full build output is intentionally outside this repository at `/tmp/unsloth-studio/studio/frontend/dist`.
- Running baseline screenshot: `evidence/upstream-chat-new-dark-1440x900.png`; browser JSON and SHA-256 manifest accompany it. It captures the actual pinned Vite UI at 1440×900 with a dark class, but backend was unavailable so model status was 502. It is not yet a ready-model or multi-turn baseline.
- An old official docs image at `/tmp/unsloth-reference-chat.png` is a cropped light-theme composer and is not used as a golden reference.
- The working `web/chat-ui` source tree is copied from the pinned checkout. `npm run build` currently succeeds after restoring the full router. It transforms 9,934 modules and emits a 2,549.96 kB minified / 781.29 kB gzip `chat` chunk, plus unrelated chunks including training, hub, settings, image, audio, video, and PDF. This is evidence that pruning is required, not evidence of an acceptable stripped result.
- `src/features/chat/chat-page.tsx` is itself an integrated Studio page (currently 9,000+ lines with projects, downloads, providers, research, browser tools, attachments, temporary chat, and settings coupling). Reusing it unchanged would keep substantial excluded behavior. The actual `src/components/assistant-ui/thread.tsx` is also a large source component file (9,290 lines) with many optional Studio integrations. T4 must identify a smaller seam or selectively retain its basic thread/composer pieces while preserving upstream styling/layout.
- Vite currently proxies `/api` and `/v1` to port 8888, which is not Kaplumba's existing server configuration. The actual local API adapter remains a later task; no successful model request has been made from this UI.
- T4 implementation now uses `src/ui.tsx`, `src/ui.css`, and `src/api.ts` as a standalone chat-only runtime. It uses the pinned source's screenshot and layout as a guide but not its TSX/CSS; this does not satisfy the current exact-copy acceptance wording. The bundle is 272.47 kB minified / 86.80 kB gzip and the Vite output is five files (index, JS, CSS, two font files plus one extra locale font); build output total is under 100 kB gzip. `node_modules` remains build-time only.
- The first browser screenshot `evidence/implementation-screenshot.md` is a Vite shell only; the server was absent, and the visible 502/model-unavailable state is expected. No fake response has been added to the product code.
- Added `ChatSummary` + `/api/v1/chat-summaries` so sidebar state does not retain every transcript. The store parses summaries from a buffered file reader and ignores message/turn JSON instead of constructing those vectors. The existing `/api/v1/chats` remains unchanged for compatibility with Yew during transition. Tests passed for ordering/body omission, malformed-file quarantine, and API route behavior.
- `scripts/gpuq status` reported model owner PID 10702, 0.1 GiB unused and 3977 MiB swap; port 3000 had no listener. No model run or real two-turn verification was attempted while the GPU owner was active.
- No memory values in `spec.md` have been measured; they are proposed acceptance budgets.
- No existing Rust or Yew application source has been changed. No Kaplumba tests have been run for this new spec.
- T2 package lock contains 635 packages (342 MB installed in the local build environment), mostly because the copied full source stylesheet imports shadcn, streamdown, animation, font and CSS plugins. Initial scaffold build succeeds, but generated CSS is 280.08 kB minified / 39.14 kB gzip and includes unused Studio styles/fonts. T4 must prune stylesheet imports, feature CSS and dependency set after retained chat components are established.

## Environment and exact commands

Reference commit check:

```sh
git -C /tmp/unsloth-studio rev-parse HEAD
```

Upstream source build and baseline:

```sh
cd /tmp/unsloth-studio/studio/frontend
npm ci --ignore-scripts
npm run build
```

The screenshot was captured from Chrome using the Vite dev server at port 5173 and Chrome DevTools Protocol. A placeholder auth token bypassed only the route guard; backend API requests still failed and are called out in the evidence record.

Initial source checks were read-only. Before any model run, follow `AGENTS.md` §10: inspect `scripts/gpuq status`, use `scripts/gpuq try --`, treat exit 75 as busy, and run only one model at once. UI/API checks should use deterministic fixtures and must not load a model.

## Handover

- Preserve unrelated current working-tree changes in `crates/engine/src/tokenizer.rs`, `crates/engine/examples/mtp_fixture_tokens.rs`, and `spec/native-mtp-decode-30pct/evidence/fixtures/` plus prefill evidence files. Do not stage these with frontend work.
- First implementation task is T1. Do not claim a visual match before capturing and comparing the pinned running upstream UI.

## Latest verification (2026-10-16)

- `npm run build` succeeds: Vite 8.0.16, 272.96 kB JS (86.95 kB gzip), 10.17 kB CSS (3.10 kB gzip).
- Browser smoke command: `CHROMEDRIVER_BIN=/tmp/kaplumba-chromedriver-155/chromedriver-mac-arm64/chromedriver CHROME_BIN='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' KAPLUMBA_EVIDENCE_DIR=spec/unsloth-chat-frontend-copy/evidence/browser scripts/browser-smoke`. Passed using `mock_web` test-only server: viewport captures, settings panel open, prompt-dependent fake streaming, socket-drop recovery. This is not proof of Rust/Metal inference.
- `scripts/build-web && cargo build --release -p kaplumba-cli --features web && cargo test -p kaplumba-server --features embedded-assets assets::tests` passed (3 embedded asset tests). Build emits existing unrelated Rust warnings.
- `git diff --check` passed.
- `scripts/gpuq status` reports model owner PID 18863, 0.2 GiB top-unused, 4402 MiB swap. Do not run a model while this owner is active; no real two-turn verification was performed.
- Socket failure handling was added in `web/chat-ui/src/api.ts`: unexpected close/error before terminal now signals the UI to clear generation state; intentional close and terminal completion do not report an error.
- T4 remains incomplete: current frontend is still an independently authored compact adaptation, and therefore does not meet the spec's direct-copy requirement. Do not ship this as completion or claim exact Unsloth parity.

## Follow-up after user screenshot (2026-10-16)

- The screenshot at 08:48:56 was captured before restoring the upstream source; it showed the previous compact recreation. The user was correct that the visible UI had not changed at that time.
- Restored `web/chat-ui/src` and `public` from the pinned upstream-import commit `d3e0270`, preserving the upstream React app/components instead of the authored `ui.tsx` recreation. `scripts/build-web && cargo build --release -p kaplumba-cli --features web` now succeeds. The current embedded `dist` is 46 MB; the upstream chat chunk is 2,549.96 kB / 781.29 kB gzip. This is not memory-efficient and includes unrelated Studio features.
- Upstream chat request seam is `src/features/chat/api/chat-api.ts::streamChatCompletions`, currently POSTing OpenAI-compatible `/v1/chat/completions`; Kaplumba instead exposes `/api/v1/stream` WebSocket plus revisioned chat CRUD. The persistence and stream adapters are not yet connected.
- No process was listening on port 3000 at follow-up check. Do not assume the user's old server automatically picked up the new release binary.
- Current state is intentionally reported incomplete: source is now the actual upstream tree, but app is not stripped or wired to Kaplumba's server. Do not mark T4/T7/T10/T11 complete.

## Unsloth UI Stripping and Model Swapping (2026-10-16)

- T4.1: Pruned Settings tabs to General, Appearance, Chat, Keyboard Shortcuts, About (`settings-tab-visibility.ts`, `settings-dialog.tsx`). Removed user avatar trigger, profile info, and account popup menu from `app-sidebar.tsx`, replacing with a direct single-user Settings NavItem.
- T4.2: Stripped Tools and Retrieval collapsible sections from `chat-settings-sheet.tsx`. Stubbed `PermissionModeDropdown` and `PermissionModeComposerPill` in `permission-mode-select.tsx` and `bypass-permissions-menu-item.tsx` to return `null`.
- T4.3: Added dynamic model discovery and swap to `crates/server`:
  - `EngineWorker::swap()` acquires the atomic run gate, sends `Message::Swap` to the owner thread to drop the previous model/executor, runs the factory closure, and returns the updated `ModelStatus`. Tested in `worker_swap_updates_executor_and_status`.
  - Added `GET /api/v1/models` (and `/api/models`) scanning `~/.kaplumba/models` (or `KAPLUMBA_MODELS_DIR`), returning sorted valid directories and `active_model`.
  - Added `POST /api/v1/models/load` (and `/api/models/load`), rejecting path traversal (`..`, `/`, `\`) and non-existent directories, executing the swap on the worker thread, and atomically updating `model` and `tokenizer_fingerprint`. Tested in `list_models_and_load_validations`. 33 server unit tests pass.
- T4.4: Wired frontend ModelSelector to `~/.kaplumba/models`:
  - In `chat-api.ts`: updated `listModels()` to fetch `/api/v1/models` (falling back to `/api/v1/status`), returning all discovered models; updated `loadModel()` to call `/api/v1/models/load`.
  - In `model-download-staging.ts`: updated `isLocalModelPath()` to recognize slash-free local model names as local, bypassing Hugging Face token requests and download staging.
  - In `chat-page.tsx`: passed `additionalOnDeviceModels={models}` to `<ModelSelector>` and guaranteed `isDownloaded: true` for local models in `handleCheckpointChange()`.
  - In `model-selector.tsx` and `pickers.tsx`: defaulted picker section to `"downloaded"` ("On Device") and rendered local model rows cleanly with `model.name` and without Hub URLs.
- T4.5: Executed browser acceptance smoke test and negative control per AGENTS.md §3.4:
  - Command: `CHROME_BIN='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' KAPLUMBA_EVIDENCE_DIR=spec/unsloth-chat-frontend-copy/evidence/browser ./scripts/browser-smoke`
  - All 6/6 browser evidence screenshots passed and were generated under `spec/unsloth-chat-frontend-copy/evidence/browser/` (`desktop.png`, `tablet.png`, `mobile.png`, `sampling.png`, `conversation.png`, `socket-loss.png`).
  - Negative control: sabotaged the sampling panel assertions in `crates/server/examples/webdriver_smoke.rs` to require `"Sabotage Nonexistent Parameter"`. Ran `./scripts/browser-smoke`, confirmed it failed with exit code 1 and exact diagnostic message: `Error: "sampling panel is missing Sabotage Nonexistent Parameter: ..."`. Reverted the sabotage and re-ran `./scripts/browser-smoke` to confirm 100% clean pass.

## Route Fallback Fix and Live Model Serving (2026-10-16)

- Root Cause Analysis:
  1. The user ran `./target/release/kaplumba` which was an older binary from 08:51 am that predated the T4.1-T4.4 implementations and lacked embedded assets for the new UI routes.
  2. In `crates/server/src/assets.rs`, unknown paths without file extensions (such as direct visits or refreshes on `/chat`) previously returned 404 plain text `"Not found"` instead of falling back to `index.html`.
  3. In `crates/server/src/api.rs`, background compatibility endpoints (e.g. `/api/chat/projects`, `/api/chat/agents-md`, `/api/health`, `/api/settings/pinned-models`, `/api/models/loras`, `/api/inference/chat/count_tokens`) returned 404 text `"Not found"`, triggering JSON parsing errors and route suspension in the UI.
  4. In `web/chat-ui/src/features/chat/api/chat-api.ts`, `getInferenceStatus` returned `model_identifier: k.model_fingerprint` (the SHA256 string) instead of `model_identifier: modelName`, causing a mismatch between `residentCheckpoint` and `inferenceCheckpoint`.
- Fixes implemented:
  - `crates/server/src/assets.rs`: Added SPA fallback so any path without a dot and not starting with `api/` serves `index.html`. Added unit test in `serves_index_and_returns_not_found_for_unknown_assets`.
  - `crates/server/src/api.rs`: Added `/openapi.json` and `/api/{*path}` compatibility stub `api_fallback` returning valid empty JSON structures. Set session cookie `Path=/; HttpOnly; SameSite=Strict`.
  - `web/chat-ui/src/features/chat/api/chat-api.ts`: Aligned `model_identifier` with `modelName` in `getInferenceStatus`.
  - Rebuilt production frontend via `./scripts/build-web` and release binary via `cargo build --release -p kaplumba-cli --features web`.
- Negative control (AGENTS.md §3.4):
  - Sabotaged `/chat` fallback test in `crates/server/src/assets.rs` to assert `StatusCode::NOT_FOUND`. Ran `cargo test -p kaplumba-server --features embedded-assets`, confirmed failure: `assertion 'left == right' failed: left: 200, right: 404`. Reverted sabotage and verified 36/36 tests pass.
  - Ran `./scripts/browser-smoke` navigating directly to root URL `/`: confirmed 100% clean pass and 6/6 browser screenshots captured.

