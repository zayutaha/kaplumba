# Tasks
- [ ] T1 baseline: ready footprint, /status memory, decode / prefill / cached-follow-up TTFT, image attach time (interleaved, 5 runs). Files: evidence/.
- [x] T2 (4f746d9, splash branch inkling-memory-trim) separate `visionImages` WeightImages, vision released at load (ModelFactory.cpp, ModelFactory.hpp, RuntimeResources.mm). Test: engine-tests + load shows no vision bytes at ready.
- [x] T3 (ade82e3; build-verified only, needs a model to test) restore on encode / release when the encoder is dropped (Runtime.cpp). Test: image request encodes identically; idle returns to baseline minus vision.
- [~] T4 (baf7f28; pool + resident report only; planner move NOT done, needs a decision, see implementation_notes.md 2026-11-29 T2-T4) memory plan / ledger: vision weights as an elastic account (MemoryPlan.cpp, MemoryAudit.cpp, Bootstrap.mm). Test: audit valid, no `denied_reservations` growth.
- [ ] T5 A/B + greedy identity (R3, R4).
- [ ] T6 R2 investigation: prefill scratch, draft, reserves, embedding table, output head: verdict each.

## Round 2 (2026-11-29, after the T2-T4 A/B in implementation_notes.md)
- [ ] T7c (Round 3: why baf7f28/c9d8c0b cold output differs from 47ddab6): NOT resolved; hypotheses H1-H5 in implementation_notes.md T7c; diagnostic binary splash-diag-resident-at-load for the coordinator's A/B; commit e81741c (test only).
- [x] T7 (commits 78c4b3b T7a policy+tests, c9d8c0b T7b wiring; full binary built; Engine.cpp touched outside the file scope, see implementation_notes.md T7; owner: vision agent; files: splash worktree /tmp/inkling-memory-trim-wt, Runtime.cpp + vision files only) release the vision weights a few seconds after the last encode finished (idle timer, not only under pressure) so the saving survives between image requests; keep restore cost unmeasurable. Test: unit tests + build; do NOT load the model (the coordinator runs the A/B).
- [ ] T8 (owner: prefill agent; research only, writes `research_prefill_scratch.md` in this folder) what the 1.15 GB shared prefill scratch holds, which of it is live only during prefill, whether it can be released between prefills / aliased with decode scratch / shrunk with no speed loss, with file:line evidence and a concrete patch design. No model loading, no edits to the engine source tree.
- [ ] T9 (owner: fixed-items agent; research only, writes `research_fixed_items.md`) the other fixed memory: embedding table 0.93 GB, output head 0.32 GB, draft model 0.43 GB, pipeline reserve 0.27 GB, runtime reserve 0.54 GB, decode scratch 0.18 GB, state pool 48 MB: for each, is it touched in steady state, can it be paged lazily or released, and what would it cost in speed; rank by GB saved per risk. No model loading, no edits.
- [ ] T10 coordinator: A/B of every candidate (interleaved, matched stock run incl. denied_reservations, greedy identity with a deterministic harness).

## Round 3
- [x] T11 (owner: prefill agent; splash worktree /tmp/imt-prefill-wt, branch imt-prefill, commit `3becb28`) idle release (30 s) of the whole prefill arena + Inkling loop prefill scratch, RoPE tables moved to their own buffer, zero invariants cleared on restore, 7 unit tests with sabotage; binary /tmp/imt-prefill-build/splash. Not yet A/B measured (coordinator, T10).
