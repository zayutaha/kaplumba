# Tasks

- [x] **T1 (done 2026-11-29, commit see git log) — Add PDF composer cards and local storage.** Modify live/source Studio pages: accept PDFs by MIME/extension, preserve image/text behavior, store saved-chat PDF Blobs in IndexedDB, add a cover-only preview and circular status, and clean up object URLs. Verify storage save/load/delete and accessible states.
- [x] **T2 (done 2026-11-29, same commit) — Preflight and gate sending.** Preflight all current PDFs through `/apply-template` as one request, use a generation token plus abort controller for stale requests, and disable Send until success. Verify success, failure, removal, retry, quota errors, and shared 64-page server limit.
- [~] **T3 (UI + request shape verified against a stub; live model run BLOCKED, see notes) — Send PDF parts and run acceptance.** Hydrate saved PDFs and serialize originals as inline file content parts; verify mixed text/image/PDF ordering, run relevant existing document/API tests, and test preflight plus chat through the live gateway and browser UI.

- [ ] **T4 — Live engine proof.** Needs a vision-capable Splash model (none on disk). Preflight a real PDF through the real server, then chat; measure cache reuse and TTFT for image-before-prompt.
- [ ] **T5 — Hidden-reasoning delay investigation** (separate spec to be written: `spec/studio-thinking-off-delay`).
