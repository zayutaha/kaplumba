# T1: Read-only runtime/offload audit

Read `AGENTS.md`, `WORKER-RULES.md`, and `spec/inkling-expert-offload-sweep/{spec.md,plan.md,tasks.md,implementation_notes.md}` first.

Write only `spec/inkling-expert-offload-sweep/t1_runtime_audit.md`. Do not edit product code or other specs, stage, or commit. Do not load/start a model, contact ports 9321/18821, run GPU jobs, benchmark, or stop/restart any service.

Inspect installed Splash CLI help, launcher/server code, runtime source and relevant docs as read-only. The current process metadata and baseline are in the spec notes. Report with exact paths and line numbers:

- What `--expert-memory` caps, how resident expert slots are allocated, and where misses read from.
- Whether CPU-memory transfer and SSD-backed streaming are distinct selectable modes on this Apple unified-memory machine; identify exact flags if they exist. Distinguish file-backed OS page cache from `--max-cache-disk` chat/KV state storage.
- Which live status counters best compare expert residency, read bytes, hit rates, prefill/decode stalls, and physical footprint.
- The exact current safe stop/restart/restore path and which process supervises/restarts the engine. Do not recommend editing `~/.kaplumba/bin/splash-studio` or persistent config. If a temporary cap experiment cannot be safely restored, say so.
- A proposed A/B/A screen sequence and which parameters must remain identical.

Separate code-confirmed facts from inference. No numeric speed prediction unless backed by Inkling measurements. Keep report concise and do not make user-facing acceptance claims.
