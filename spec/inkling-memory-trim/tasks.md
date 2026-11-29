# Tasks
- [ ] T1 baseline: ready footprint, /status memory, decode / prefill / cached-follow-up TTFT, image attach time (interleaved, 5 runs). Files: evidence/.
- [x] T2 (4f746d9, splash branch inkling-memory-trim) separate `visionImages` WeightImages, vision released at load (ModelFactory.cpp, ModelFactory.hpp, RuntimeResources.mm). Test: engine-tests + load shows no vision bytes at ready.
- [x] T3 (ade82e3; build-verified only, needs a model to test) restore on encode / release when the encoder is dropped (Runtime.cpp). Test: image request encodes identically; idle returns to baseline minus vision.
- [~] T4 (baf7f28; pool + resident report only; planner move NOT done, needs a decision, see implementation_notes.md 2026-11-29 T2-T4) memory plan / ledger: vision weights as an elastic account (MemoryPlan.cpp, MemoryAudit.cpp, Bootstrap.mm). Test: audit valid, no `denied_reservations` growth.
- [ ] T5 A/B + greedy identity (R3, R4).
- [ ] T6 R2 investigation: prefill scratch, draft, reserves, embedding table, output head: verdict each.
