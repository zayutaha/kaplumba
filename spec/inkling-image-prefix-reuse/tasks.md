# Tasks

- [ ] **T1 — Reproduce and locate the image-prefix miss.** Inspect the Studio history serialization, rendered tokens/image spans, and native cache/state lifecycle. Add or adapt a deterministic model-free regression fixture if needed. Test: relevant server/engine fixture reproduces the old miss; record cache events and cause.
- [ ] **T2 — Preserve reusable state for an appended image.** Change only the proven failure point and add a regression test that fails against the old behavior. Test: exact image/salt identity, compatible prefix reuse, changed-image rejection, and fallback/reclaim progress.
- [ ] **T3 — Verify Studio image follow-up.** Run the relevant server/engine test suites and one isolated Studio image-follow-up sequence. Test: stream, stop, follow-up, and native `reused_tokens > 0`; record pressure/footprint evidence and update notes.
