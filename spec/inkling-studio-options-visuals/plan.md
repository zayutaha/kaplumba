# Technical plan

## Architecture and data flow

The existing page at `~/.kaplumba/bin/stack-s93/root/server/studio.html` stores settings locally, builds the next request from `/studio-assets/models.json`, and sends chat requests through the Studio gateway. The page currently has typeahead prefill and a shared `cache_salt`; settings must remain inert until a real generation request. Exact prefix matching remains the engine's responsibility and must be evidenced from cache metadata. Keep all search/tool schemas in the request regardless of their toggles. Enforce disabled groups in the page's tool dispatcher, and place a hidden system policy message immediately before the newest user turn; this keeps past chat tokens ahead of the changing policy suffix.

The composer sends images as data URLs through the current image request path. Reuse its `addFiles` validator for picker and drop events; fix event routing/overlay behavior rather than inventing a second attachment path.

Tool schemas and execution live in `server/studio_tools.py`; `server/studio_gateway.py` serves the tool API. Add `draw_chart` as validated structured input converted to SVG through the same sanitizer. The page recognizes both drawing tools for animation, automatic expansion, and safe blob rendering.

Skills use a compact registry/index plus a built-in Markdown file and user Markdown files under `~/.kaplumba/studio-skills/`. Gateway routes expose list/read/write operations with strict ids and file validation. The model receives a short index and can load a full skill only through list/read tools. Studio provides editor/upload/delete controls.

## File ownership and sequencing

1. UI worker owns only `studio.html`: audit request construction/settings, suppress setting-triggered prefill, keep tool schemas stable and gate execution by setting, append hidden disabled-group policy after shared history, fix drag/drop and completion scrolling, add Drawing animation and safe inline rendering for `draw_chart`, and build the Skills UI against the API contract below. Check rendered prompt diffs and cache measurements for effort changes.
1a. T1c Luna worker owns only `studio.html`: remove history-only warmup and prevent option changes from issuing completion/prefill requests. Coordinator performs live cache verification on the one running Splash service.
1b. T1d Luna worker performs a read-only audit of the installed Splash prefix-cache path and Studio request identity to explain the observed mismatch between long common token prefixes and zero reported cache reuse. No service requests or model loads; coordinator owns any later live verification or implementation.
1c. Coordinator captures exact outgoing request bodies and matching cache/state counters on an already-authorized live request; use the existing model process, then choose a narrow fix only if the evidence identifies one. T1e found Search/Tools suffixes reuse 2,944 tokens, but Thinking on/off each report cache=0 with ~2,912 common prefix tokens and `lost_state=true`.
1d. T1f Luna read-only audit found that engine identity is exact 32-token blocks + image spans + cache salt; Thinking changes template-rendered tokens but is not a separate engine identity field. It explains `LCP=2,912` with `cache=0` as matching KV blocks without a resumable composite state; the counters do not prove what evicted/unpublished that state. No cache fix is justified until state lifecycle and served build identity are established.
1e. T1g Luna read-only audit verified `splash-profile-src` as the exact source tree for the active engine by recomputing its deterministic identity with production Makefile constants; it matches the packaged binary's `src-0fd8…` id. T1h traces state capture/retention/eviction at a shared prefix.
1f. T1i coordinator tests the existing temporary SSD cache tier with a strict 1 GiB quota/write ceiling and persistence off. Keep model, weights, KV format, expert cache, sampler, and prompt sequence fixed; use the already-authorized service benchmark restart, one model process only. Compare state source and OS footprint, and roll back to the existing zero-disk-cache configuration unless it preserves the exact prefix without increasing footprint or harming the answer.
2. Server worker owns only `studio_tools.py`, `studio_gateway.py`, and a new bundled skill Markdown asset: chart validation/rendering and Skills APIs/tools/storage. It must not edit `studio.html`.
3. Coordinator installs reviewed changes, checks API/UI contract, runs browser tests and cache measurements serially against the one existing Splash instance, then records evidence and updates `tasks.md`.

## Interfaces and storage

- `draw_chart` accepts `kind` (`bar`, `line`, `scatter`), `title`, `x_label`, `y_label`, and bounded labeled numeric data. Server returns one sanitized SVG string in the standard tool `output` field.
- Skills API: `GET /studio/skills` returns ids, names, descriptions, and built-in/read-only flags; `GET /studio/skills/<id>` reads content; `POST` creates/replaces a user skill; `DELETE` removes a user skill. JSON body contains id, name, description, and Markdown content. IDs are normalized slugs and resolved only under the configured local skill directory.
- Skill model tools: `list_skills` returns the compact index; `read_skill` accepts one registered id and returns Markdown. No arbitrary filesystem path is accepted.
- User files use `~/.kaplumba/studio-skills/<id>.md`, atomic writes, UTF-8, 64 KiB cap, and symlink/path containment checks.
- Cache salt remains stable for the static system prefix. Per-chat date/tool settings are included in the prefix as today; only byte-identical prefixes may hit. Do not explicitly prefill on setting changes.

## Risks and fallbacks

- Some sampling fields are backend-specific. Compare the live `/v1/models` metadata and outgoing request; hide unsupported controls rather than implying they work.
- Search/Tools toggles must not alter schemas. Disabled tools are still declared, but the UI dispatcher denies their execution. Append the hidden policy after prior history so it only changes the request suffix.
- Drag events can be intercepted by child buttons or browser navigation. Use capture-safe `dragover`/`drop` handlers on composer and prevent default navigation only for file payloads.
- Chart input can create unsafe or unreadable SVG. Bound data count/value magnitude, escape all text, generate SVG server-side, sanitize it, and reject malformed inputs.
- Skills write routes are local-only and same-origin; enforce ids, content size, MIME/extension, and path containment server-side, not only in the browser.
- If no shared system prefix cache hit is reported, inspect actual rendered prompt token ids and cache salt. Do not weaken cache isolation to force a hit.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–3 Run settings, no setting prefill, exact prefix reuse | T1, T1c, T1d, T1e, T1f, T3 |
| 4 Drag/drop image | T1 |
| 5–6 Drawing progress and graph illustration | T1 (UI), T2 (server) |
| 7 Skills UI | T1; Skills API/tools/storage T2 |
| 8–12 Browser, cache, service, completion-scroll and repeated-prefill acceptance | T1c, T1d, T1e, T1f, T3 |
| 13–16 Cache-state lifecycle, source/build identity, temporary SSD tier | T1f, T1g, T1h, T1i, T3 |
