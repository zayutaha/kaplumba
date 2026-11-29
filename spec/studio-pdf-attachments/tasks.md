# Tasks

- [ ] **T1 — Add PDF composer cards.** Modify the live and source `server/studio.html` files: accept PDF files by MIME/extension, keep existing image/text attachment behavior, add a cover-only preview card and circular processing/error status, and clean up object URLs on remove/send. Verify detection, appearance, and accessibility.
- [ ] **T2 — Preflight and gate sending.** In the same Studio pages, preflight all current PDFs through `/apply-template` as one request, use a generation token plus abort controller for stale requests, and disable Send until success. Verify success, failure, removal, retry, and shared 64-page server limit.
- [ ] **T3 — Send PDF parts and run acceptance.** Serialize original PDFs as inline file content parts in the user turn; verify mixed text/image/PDF ordering, run relevant existing document/API tests, and test preflight plus chat through the live gateway and browser UI.
