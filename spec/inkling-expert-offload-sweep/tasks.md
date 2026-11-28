# Tasks

- [ ] T1 — Read-only Luna audit of installed Splash source/help and server launch path. Identify expert-cache, host/file-backed expert streaming, and disk chat-state controls; write a safe direct restart/restore recipe. Files: `t1_runtime_audit.md`; no model or service request.
- [ ] T2 — Coordinator validates the audit, records exact 8 GiB restore args and active model/build/KV identity, and defines the reversible per-cap procedure. No persistent launcher/config edits.
- [ ] T3 — Coordinator serially tests supported lower expert-cache caps against the 8 GiB baseline with one model at a time. Collect matching throughput, expert residency/hit-rate, cache metadata, and physical footprint; restore 8 GiB after each cap.
- [ ] T4 — Verify restored Studio service, summarize lowest measured footprint and speed tradeoffs, and leave any engine implementation proposal for a separately specified task.
