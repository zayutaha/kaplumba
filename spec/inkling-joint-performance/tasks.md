# Tasks

- [x] T1 — Luna wrote `feasibility.md` and handover findings. Cross-checked numeric bounds against recorded results and source. Whitespace checks passed. No model loads, live traffic or product edits. Report commit `b5fc4aa9`.
- [ ] T2 — After reviewing T1, name the source files, exactness gates and fail-first experiments in focused specs. Probe candidates one at a time, recording joint speed and memory results.
  - [x] T2a — Luna added diagnostic route records in isolated Splash `runtime/model/ExpertStore.cpp`. Full worker fixture passed off/on. The reviewed patch built and passed the focused fixture, corruption and dropped-event checks, then passed again after restoration. Patch, build identity and evidence committed in `686b5a70`. No model load.
  - [x] T2b.1 — Added `replay_routes.rb` and the native/prepared Inkling layer ledger. Synthetic tests, fail-first miss/sequence checks and CLI on archived trace samples passed. Commit `f3606b85`. No model load.
  - [ ] T2b.2 — Complete the isolated one-model performance and memory capture. Score observed and counterfactual residency, late loads, sampled yield and aligned memory.
    - [x] T2b.2a — Captured representative routes and sampled output on the explicitly approved idle window: cold 1K/8K/16K prompts and one seeded 8K prime/follow-up. Validated all 10,258 route events and replayed at 2.5/3.3 GB. Evidence `evidence/live-route-trace-20261130/`; commit `1112143b`.
    - [ ] T2b.2b — Capture all remaining agreed repeats/cases, align read-completion and verify-yield timing, and measure whole-stack active footprint with per-sample KV and attributable file-cache accounting; then replay and score late loads against the actual cycle deadline.
- [ ] T-final — Run all 21 acceptance workloads and the Studio check through one qualifying build. Archive raw evidence and verify the active physical memory accounting.
