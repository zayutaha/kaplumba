# Implementation notes

## Current status

Spec/plan were committed as `d05a091`. T1 source audit/capture: `d8b8481`. T2 Vite scaffold: `199c6e4`. The frontend currently shows a scaffold placeholder; chat UI and Rust transport have not yet been implemented.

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
