# Tasks

- [x] **T1 (done 2026-11-29, commit see git log) — Add PDF composer cards and local storage.** Modify live/source Studio pages: accept PDFs by MIME/extension, preserve image/text behavior, store saved-chat PDF Blobs in IndexedDB, add a cover-only preview and circular status, and clean up object URLs. Verify storage save/load/delete and accessible states.
- [x] **T2 (done 2026-11-29, same commit) — Preflight and gate sending.** Preflight all current PDFs through `/apply-template` as one request, use a generation token plus abort controller for stale requests, and disable Send until success. Verify success, failure, removal, retry, quota errors, and shared 64-page server limit.
- [x] **T3 (verified on the stub AND live on Splash Inkling, see notes) — Send PDF parts and run acceptance.** Hydrate saved PDFs and serialize originals as inline file content parts; verify mixed text/image/PDF ordering, run relevant existing document/API tests, and test preflight plus chat through the live gateway and browser UI.

- [x] **T4 — Live engine proof (done on Inkling).** Preflight, 64-page rejection, follow-up cache reuse and TTFT measured. Image-first prefill is a measured NEGATIVE on splash-1.7.3 (see notes).
- [x] **T5 — Hidden-reasoning delay investigated** -> `spec/studio-thinking-off-delay`.

- [x] **T6 — Page-image PDF input, fully processed on attach, 32k answers, follow-up cache fix** (this session; see notes 'late'). Gateway `studio_pdf.py` + `studio_gateway.py`, page `studio.html`, `models.json`, launcher `--max-concurrent-requests 2`. Live-verified in Firefox on 58- and 40-page PDFs; stub suite 29/29.
- [ ] **T7 — 1000 tok/s prompt processing** — not met (engine ~470-590 tok/s). Needs engine work, tracked by `spec/inkling-performance-100tps` / `inkling-prefill-profile`.
- [ ] **T8 — Unit tests for `studio_pdf.py`** and a repeat of the 2-lane follow-up result as a median over >=5 runs (A/B against 1 lane), per AGENTS 10.2 #5.
