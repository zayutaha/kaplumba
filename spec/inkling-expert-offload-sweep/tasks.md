# Tasks

- [x] T1 — Luna audited installed source/help: `--expert-memory` controls resident RAM expert slots; uncached experts are read from stored weight files; no explicit CPU-vs-SSD mode exists; `--max-cache-disk` affects chat/KV state only. Report: `t1_runtime_audit.md`. Luna could not establish a restart route; coordinator has since recorded the exact live `server.server` argv/cwd and will validate a temporary direct launch in T2 without persistent edits.
- [x] T2 — Coordinator validated the audit and temporary direct restart/restore path; exact arguments and model/build/KV identity are recorded in `implementation_notes.md`. No persistent launcher/config edits. Evidence commit: pending.
- [ ] T3 — Coordinator serially tests supported lower expert-cache caps against the 8 GiB baseline with one model at a time. Collect matching throughput, expert residency/hit-rate, cache metadata, and physical footprint; restore 8 GiB after each cap.
- [ ] T4 — Verify restored Studio service, summarize lowest measured footprint and speed tradeoffs, and leave any engine implementation proposal for a separately specified task.
