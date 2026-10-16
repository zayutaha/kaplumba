# Pinned upstream baseline

- Repository: `https://github.com/unslothai/unsloth.git`
- Sparse checkout: `/tmp/unsloth-studio`
- Commit: `ec411c3f74495cabbe9236be9e1b6ad32d4960ba`
- Frontend: `studio/frontend` (React 19, TypeScript, Vite 8; not Next.js)
- License file: `studio/LICENSE.AGPL-3.0`; frontend package `unsloth-theme` is `private` and source files carry `SPDX-License-Identifier: AGPL-3.0-only`.
- Build command: `npm ci --ignore-scripts && npm run build` (Node 23.11.0/npm 10.9.2 in this environment).
- Build succeeded. Vite reports the active chat lazy chunk at 2,549.97 kB minified / 781.29 kB gzip. `dist/` is 46 MB including all feature chunks and assets. This is the full Studio build, not the proposed stripped app or a memory measurement.
- Browser capture: actual pinned Vite app at `http://127.0.0.1:5173/chat`, 1440×900, device scale factor 1, document class `dark`; capture is `upstream-chat-new-dark-1440x900.png`. The temporary browser profile supplied a placeholder local auth token solely to pass the route guard. The backend was absent and displayed `Request failed (502)`/`Select model`; no generation or backend behavior was represented.
- Screenshot displays the active sidebar (including Studio sections to remove), top model selection/status, empty-chat welcome and composer, and settings panel text in DOM. The rendered screenshot shows the closed settings sheet. It is a visual source baseline, not yet an interaction trace or a ready-model golden.
- SHA-256 values for active source files, package metadata, and lockfile are in `upstream-source.sha256`.

## Active source entry points

- `src/main.tsx` → `src/app/app.tsx` → TanStack router.
- `src/app/routes/__root.tsx` owns the active app shell. Its mounted branch renders `AppSidebar`, `Navbar`, and persistent `ChatPage`.
- `src/components/app-sidebar.tsx` exports active `AppSidebar` at line 1233.
- `src/features/chat/chat-page.tsx` exports active `ChatPage` at line 2671 and composes source `Thread` and `ChatSettingsPanel`.
- `src/components/assistant-ui/thread.tsx` is the active source transcript/composer tree; it imports attachment, audio, tool, research, project, prompt library, and other non-basic Studio modules. The file needs targeted pruning before it can be used as the small chat runtime.
- `src/features/chat/chat-settings-sheet.tsx` exports `ChatSettingsPanel` at line 488; sampling section has UI and semantics for more than the current Kaplumba engine exposes.
- `src/features/chat/runtime-provider.tsx` contains the assistant-ui runtime and remote-history integration; it also imports attachment, audio, external-provider, research, tools, and recovery features.
- `src/index.css` contains the source's dark tokens, fonts, composer, and many unrelated feature styles. Retain the original source rules used by retained components and prune only with visual checks.

`src/features/chat/thread-sidebar.tsx` is not mounted by the active root and is not the source sidebar.

## Build output observation

The full upstream app splits feature routes, but the active `/chat` chunk is 2.55 MB because chat itself carries many Studio-only features. The stripped app must have a measured smaller dependency/build result; the acceptance budget is not inferred from this reference.
