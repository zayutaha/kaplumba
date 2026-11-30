# Tasks

- [ ] T1 — Add top-level local model discovery and compatibility records in `spec/studio-rich-components/work/studio_gateway.py` support module(s); exclude draft-only targets, use local family-matched drafts, and validate path-safe catalog IDs. Test supported, unsupported, draft-only, malformed, and traversal cases.
- [ ] T2 — Add model-switch supervision in `spec/studio-pdf-attachments/gateway/splash-studio` and gateway control routes in `spec/studio-rich-components/work/studio_gateway.py`; serialize stop/start, keep one backend, and roll back on startup failure. Test lifecycle and failure recovery with stub backends.
- [ ] T3 — Add the Studio model picker and transition/profile refresh in `spec/studio-rich-components/work/studio.html`; preserve chats and disable switching during generation. Test enabled/disabled entries, loading, failure, and successful selection in browser.
- [ ] T4 — Back up and deploy the verified source to `~/.kaplumba/bin` and `~/.kaplumba/bin/stack-s93/root/server`; smoke-test Prime and current Inkling switching through Studio; confirm one backend at a time. Record backup path and evidence.
