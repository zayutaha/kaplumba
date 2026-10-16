# Technical plan

## Architecture and data flow

Copy the active Unsloth Studio frontend from the pinned checkout into `web/chat-ui/`, then prune route registration and imports down to the dark chat experience. The shipped app is a static Vite build. `crates/server` serves those files from its existing `embedded-assets` feature, and the browser calls same-origin `/api/v1/*` routes. Keep the assistant-ui runtime and retained upstream chat components; isolate Kaplumba-specific differences in a small transport/settings adapter rather than replacing the upstream UI state model.

Data flow:

1. Browser loads the embedded app and calls `/api/v1/session` and `/api/v1/status`.
2. Frontend lists chats from the Kaplumba Rust store, opens the selected transcript, and sends typed requests to the run API.
3. Rust validates loopback Host/Origin/session, persists the user turn and run state, and sends one request through the existing single-worker engine.
4. Stream events update the source assistant-ui thread; completion persists the assistant turn and exact token IDs. Cancel/edit/regenerate use existing run controls or narrowly extended server endpoints.
5. Rust chat files remain the only authoritative transcript store. The browser keeps only active UI state and bounded summaries.

## Upstream source map

Reference checkout: `/tmp/unsloth-studio/studio/frontend`, commit `ec411c3f74495cabbe9236be9e1b6ad32d4960ba`.

| Upstream touchpoint | Role | Intended treatment |
|---|---|---|
| `src/app/routes/__root.tsx` | Active root layout mounts `AppSidebar`, `Navbar`, and `ChatPage` | Copy retained chat shell; remove unrelated route/app branches |
| `src/components/app-sidebar.tsx` | Active sidebar and recent chat navigation | Copy and prune unrelated navigation/actions; preserve source styling |
| `src/features/chat/chat-page.tsx` | Active chat page, header/model status, runtime connection | Copy chat behavior; replace model switching with status identity |
| `src/components/assistant-ui/thread.tsx` | Welcome, composer, assistant/user message rendering and actions | Copy retained components and their runtime semantics |
| `src/components/assistant-ui/user-message-actions.tsx` | User message actions | Copy retained actions |
| `src/features/chat/chat-settings-sheet.tsx` | Sampling panel, numeric inputs, sliders, help text | Copy retained sampling and system prompt settings |
| `src/features/chat/runtime-provider.tsx` | Assistant-ui runtime and history integration | Keep retained runtime; adapt persistence/stream transport |
| `src/features/chat/api/chat-adapter.ts` | Runtime to generation and transcript adapter | Trim feature-only paths and connect Rust endpoints |
| `src/features/chat/api/chat-generation-api.ts` | Durable generation run lifecycle and event replay | Reuse concepts/semantics through Rust-compatible adapter |
| `src/features/chat/utils/chat-history-storage.ts` | Backend-authoritative conversation storage behavior | Keep API-backed storage model; Rust store remains authority |
| `src/features/chat/utils/thread-scoped-settings.ts` | Per-thread settings snapshot behavior | Preserve thread settings where part of active chat flow |
| `src/index.css` | Dark tokens, typography, composer and chat styling | Copy retained CSS/tokens/fonts; remove unused feature styles carefully |
| `public/fonts/` and retained public assets | Source fonts and chat art | Copy only used files with source/license notices |

Do not use `src/features/chat/thread-sidebar.tsx` as the reference sidebar: it is not imported by the active root. Reconfirm the component graph and line locations at the pinned commit before copying.

## Repository touchpoints

| Path | Current behavior | Intended change |
|---|---|---|
| `web/chat-ui/` (new) | None | Vite React app containing the copied/pruned active chat source, lockfile, assets, source manifest, and build scripts. Pruned of users/profiles, Data tab, unused settings tabs, Tools/Retrieval sections, and permission controls. ModelSelector wired to list and switch models from `~/.kaplumba/models`. |
| `crates/server/src/api.rs` | Loopback session/status/chat CRUD and WebSocket stream API | Add endpoints for model discovery (`GET /api/v1/models`) and model switching (`POST /api/v1/models/load`); retain origin/session checks and bounded buffers |
| `crates/server/src/store.rs` | Versioned JSON chat files under `~/.kaplumba/chats` | Preserve current file format; add backward-compatible fields only if source actions require them |
| `crates/server/src/worker.rs` | Single engine owner/run worker | Keep one active engine and model; support dynamic model switching via swap message; expose progress/cancel needed by copied runtime |
| `crates/chat-protocol/src/lib.rs` | Shared chat, run, sampling DTOs | Extend with explicit supported sampling capabilities and any versioned source interaction state |
| `crates/server/src/assets.rs`, `crates/server/build.rs` | Embedded static assets from `dist` | Point optional packaging at `web/chat-ui/dist` and preserve safe path/MIME handling |
| `crates/cli/Cargo.toml`, `crates/cli/src/serve.rs` | Optional embedded-assets web server | Wire Vite build to `--serve`; ordinary runtime remains one Rust process |
| `crates/web-ui/`, `scripts/build-web`, `scripts/check-web`, `scripts/browser-smoke` | Yew/Trunk UI and smoke path | Retire after new app builds, embeds, and acceptance checks pass; replace scripts with frontend build/smoke equivalents |
| `spec/unsloth-chat-frontend-copy/` | This plan | Record task status, source provenance, evidence, measurements, and implementation decisions |

## Interfaces and storage

- Keep same-origin requests on the existing loopback URL and maintain `/api/v1/session` cookie and request origin checks.
- Use Rust server DTOs as the stable Kaplumba boundary. The frontend adapter maps upstream assistant-ui message/run structures to these DTOs and maps sampling fields only when they have an engine effect.
- Rust `ChatStore` remains authoritative at `~/.kaplumba/chats`; no browser database becomes a second source of truth. Existing exact token IDs and records must survive opening, editing, regeneration, reload, and migration.
- Inspect existing `/api/v1/stream` semantics before extending it. If durable event replay is necessary for source behavior, add bounded server-side run events and cursor-based replay without introducing a second model queue.
- Preserve source settings snapshots where needed per chat. Treat unsupported parameters, model-specific caps, and effective defaults explicitly in status/settings DTOs. Resolve the source top-k-off and seed-width differences against the current engine before exposing the UI controls.
- Preserve AGPL source headers and create `web/chat-ui/THIRD_PARTY_NOTICES.md` with source commit, dependency licenses, copied asset provenance, and an explicit statement that upstream code remains under its license.

## Memory and performance design

- Build a minimal dependency graph from copied chat components. Remove packages used only by removed Studio features (including flow graphs, document/PDF processing, charting, desktop plugins, and model catalog/download code) after confirming they are unreachable.
- Keep one active conversation transcript mounted. Sidebar summaries are bounded and paged/virtualized; switching conversations releases previous message trees and subscriptions.
- Lazy-load code highlighting/math/renderers only if retained upstream chat uses them; bound render work during token streaming and avoid reprocessing the entire transcript for each delta.
- Avoid duplicate transcript caches, unbounded event buffers, hidden runtimes per chat, and browser persistence of full message bodies.
- Measure JS heap after explicit GC, browser process physical footprint including workers, and Rust process physical footprint (`/usr/bin/time -l` on macOS). Do not infer total footprint from `ru_maxrss` or `vm_stat` free pages.
- Compare copied app and pinned full upstream with the same deterministic fixture. Record baseline and result before claiming savings. No model is needed for UI memory tests; one real-model end-to-end run follows `scripts/gpuq status` and `scripts/gpuq try --`.

## Sequencing and dependencies

1. Record upstream source tree, license/asset manifest, and running dark baseline screenshots/traces at the pinned commit.
2. Create Vite build scaffold and lockfile, copy active source tree, and retain notices.
3. Prune routes/components/dependencies to the approved basic chat scope while preserving active source UI composition and styles.
4. Implement frontend adapter to the existing Rust APIs; extend protocol/server/storage only where required by retained source behavior.
5. Add settings capability mapping and keep unsupported controls from silently no-oping.
6. Package static assets into the existing `--serve` binary and replace Yew/Trunk build instructions.
7. Add differential browser behavior/visual checks and memory measurement harness; verify failures using negative controls.
8. Run model-free build/API checks, then one real two-turn model check under GPU queue discipline; record TTFT/decode deltas.
9. Retire obsolete Yew frontend and mocks only after the replacement is proven and normal launch cannot select a mock path.

## Risks and fallbacks

- Upstream source is AGPL-3.0-only while the workspace is MIT. Preserve notices and document distribution implications; do not silently change licensing metadata. If packaging cannot preserve the applicable source obligations, stop distribution work and surface the concrete blocker.
- The upstream app's Python backend uses durable runs, SQLite, and richer settings; this spec copies only its frontend and adapts it to Rust. Where UI semantics rely on backend features absent from Kaplumba, map them to bounded Rust behavior or record an implementation gap before broad rewrites.
- Pruning CSS or dependency imports can change visual output. Use source-vs-copy screenshot comparison after each pruning step and retain needed style tokens/assets.
- Upstream sampling defaults/capabilities differ from engine semantics. Do not fake unsupported controls; use engine capabilities, disable unsupported input with a clear explanation, or add an exact engine mapping before exposing it.
- Source APIs and implementation may have changed if `/tmp` is cleared. Reclone the exact commit and verify hashes before continuing; never follow current `main` silently.
- Memory budgets are targets, not evidence. If measured values exceed them, profile retained DOM/state and renderer cost before relaxing the target.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 source pin/provenance/active tree | T1, T2 |
| R2 direct visual source copy, dark-only, Kaplumba branding | T1–T4, T11 |
| R3 basic saved chat and source actions | T3, T5–T7, T11 |
| R4 source sampling/system prompt with truthful engine mapping | T3, T6 |
| R5 same-origin Rust API and real stream | T5–T7, T9–T11 |
| R6 authoritative compatible saved chat persistence | T5, T7, T10 |
| R7 bounded UI/runtime memory | T4, T8, T11 |
| R8 embedded static build | T2, T9, T10 |
| R9 retire Yew after acceptance | T10 |
| R10 real app vs test fixture distinction | T1, T9, T11 |
| R11 preserve engine behavior and measure regression | T6, T11 |
| R12 end-to-end evidence and negative controls | T1, T11, T12 |
