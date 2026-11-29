# Tasks
- [ ] T1 baseline: ready footprint, /status memory, decode / prefill / cached-follow-up TTFT, image attach time (interleaved, 5 runs). Files: evidence/.
- [ ] T2 separate `visionImages` WeightImages, vision released at load (ModelFactory.cpp, ModelFactory.hpp, RuntimeResources.mm). Test: engine-tests + load shows no vision bytes at ready.
- [ ] T3 restore on encode / release when the encoder is dropped (Runtime.cpp). Test: image request encodes identically; idle returns to baseline minus vision.
- [ ] T4 memory plan / ledger: vision weights as an elastic account (MemoryPlan.cpp, MemoryAudit.cpp, Bootstrap.mm). Test: audit valid, no `denied_reservations` growth.
- [ ] T5 A/B + greedy identity (R3, R4).
- [ ] T6 R2 investigation: prefill scratch, draft, reserves, embedding table, output head: verdict each.
