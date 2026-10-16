# Implementation notes

## Current status

Spec and plan drafted; implementation has not started. This records source inspection and constraints so the implementation can proceed from pinned evidence.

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

- No upstream npm install or running frontend baseline was captured yet.
- An old official docs image at `/tmp/unsloth-reference-chat.png` is a cropped light-theme composer and is not a valid golden reference for the pinned dark UI.
- No memory values in `spec.md` have been measured; they are proposed acceptance budgets.
- No application source has been changed and no tests have been run for this new spec.

## Environment and exact commands

Reference commit check:

```sh
git -C /tmp/unsloth-studio rev-parse HEAD
```

Initial source checks were read-only. Before any model run, follow `AGENTS.md` §10: inspect `scripts/gpuq status`, use `scripts/gpuq try --`, treat exit 75 as busy, and run only one model at once. UI/API checks should use deterministic fixtures and must not load a model.

## Handover

- Preserve unrelated current working-tree changes in `crates/engine/src/tokenizer.rs`, `crates/engine/examples/mtp_fixture_tokens.rs`, and `spec/native-mtp-decode-30pct/evidence/fixtures/` plus prefill evidence files. Do not stage these with frontend work.
- First implementation task is T1. Do not claim a visual match before capturing and comparing the pinned running upstream UI.
