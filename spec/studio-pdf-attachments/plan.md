# Plan

## Architecture and data flow

The browser accepts a PDF, stores a data URL for the normal chat request, and creates a temporary object URL for the first-page cover preview. A single preflight for the current PDF attachment set posts the same inline `file` parts to Studio's existing `/apply-template` gateway route. The server's existing `apply_template()` path parses the PDF with the bounded PDFium worker, renders every page, extracts page text, and places rendered page results in its digest-keyed in-memory cache. The browser keeps Send disabled until the preflight succeeds. The eventual `/v1/chat/completions` request sends the original PDFs; the digest cache avoids rendering them a second time.

```text
PDF selected/dropped
       │
       ├── cover preview URL ──> first page only + circular spinner
       │
       └── /apply-template ──> existing bounded PDFium render/cache
                                      │ success
                                      ▼
                               Send becomes available
                                      │
                                      ▼
                           chat request with PDF file parts
                                      │
                         cached page images + extracted text
```

## Touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/studio.html` (live page): file input `accept`, `addFiles()`, `renderFiles()`, `apiMessages()`, `send()`, and attachment CSS.
- `~/.kaplumba/dev/wt-rebuild/server/studio.html` (editable source worktree): mirror the PDF-specific UI behavior without replacing its unrelated dirty changes.
- Existing `server/studio_gateway.py`: proxies `/apply-template` and `/v1/chat/completions`; no gateway protocol change expected.
- Existing `server/api_shapes.py`, `server/documents.py`, `server/document_worker.py`: accept inline PDF file parts, enforce budgets, render page images/text, and cache pages; expected to remain unchanged.
- `dev/tests/server/test_documents.py` and existing API-shape tests: validate existing PDF boundaries. Add Studio-specific prompt/attachment regression coverage alongside the spec harness.

## Interface and lifecycle

- File picker and drop produce the existing attachment objects plus PDF state: stable attachment id, filename, inline data URL for the current page lifetime, object URL, processing state, and optional error. Save the Blob in IndexedDB before making the attachment sendable; store only the id and filename with the localStorage chat record, and hydrate the Blob when opening a saved chat.
- Preflight body uses the same request options and message serializer as chat, with one user message carrying all current PDF file parts; `_splash_token_ids` is optional and must not require `SPLASH_TYPEAHEAD` to be enabled. The `/apply-template` response text is ignored; successful HTTP completion means preparation succeeded.
- The cover preview uses a temporary object URL with the browser PDF viewer fixed to page one. The original PDF data URL, not the object URL, is serialized to the backend.
- Multiple PDFs are preflighted as one request so `DocumentBudget.remaining_pages` enforces a shared 64-page limit. Cancellation/version checks prevent removed files from being marked ready by stale async completion. Deleting a chat or clearing chats removes stored PDF Blobs referenced by those messages; temporary chats skip IndexedDB.
- Chat serialization emits `{type:"file",file:{filename,file_data}}` in the user content list in attachment order. Text and image parts remain adjacent in their existing order.
- Send availability is false whenever any PDF is processing or failed; removing failed PDFs restores normal send availability.

## Sequencing

1. T1: Add PDF attachment model, MIME/extension detection, cover preview, spinner, and accessible preparation/error states.
2. T2: Preflight the entire PDF set through `/apply-template`, enforce readiness gating, and handle stale/removal/cancellation cases.
3. T3: Serialize inline PDF file parts with existing text/images and verify end-to-end through the live Studio gateway.

## Risks and fallbacks

- Browser PDF plug-in rendering varies. If the embedded object URL does not reliably show page one in Safari, use an available local PDF preview mechanism without adding a second server renderer.
- `apply-template` must actually execute document preparation on the live backend. Verify it with a real small PDF before depending on the document render cache.
- Multiple rapid attachment changes can race preflight completion; use a generation id and abort controller, and do not trust stale results.
- Many page images may still exceed the model's context even under the 64-page renderer limit. The existing server returns explicit errors; surface them and leave Send disabled until the user removes or changes the PDFs.
- Studio currently stores chat JSON in localStorage. Do not embed PDF base64 there; IndexedDB quota failures must leave the attachment in an error state and disable Send.
- The live page is installed under `~/.kaplumba/bin/stack-s93/root`, while the corresponding source worktree has unrelated uncommitted UI edits. Patch narrowly and do not stage or overwrite unrelated source changes.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| PDF picker/drop and cover/status states | T1 |
| Shared page cap and send gating | T2 |
| Inline PDF payload with all pages and text | T3 |
| Cleanup, retry/removal, stale result safety | T2 |
| Preserve existing UI and streaming paths | T1, T3 |
| Browser and live gateway proof | T3 |
