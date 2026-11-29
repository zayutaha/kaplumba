# Tasks

- [x] T1 — Luna wrote `feasibility.md` and handover findings. Cross-checked numeric bounds against recorded results and source. Whitespace checks passed. No model loads, live traffic or product edits. Report commit `b5fc4aa9`.
- [ ] T2 — After reviewing T1, name the source files, exactness gates and fail-first experiments in focused specs. Probe candidates one at a time, recording joint speed and memory results.
  - [x] T2a — Luna added diagnostic route records in isolated Splash `runtime/model/ExpertStore.cpp`. Full worker fixture passed off/on. The reviewed patch built and passed the focused fixture, corruption and dropped-event checks, then passed again after restoration. Patch, build identity and evidence committed in `686b5a70`. No model load.
  - [ ] T2b.1 — Add `replay_routes.rb` and a native/prepared Inkling layer ledger. Prove the replay preserves stage residency, handles variable slot sizes, and rejects a dropped event on synthetic data. No model load.
  - [ ] T2b.2 — Use the isolated engine in a one-model window to capture and replay per-request data. Score observed and counterfactual residency, late loads, sampled yield and aligned memory. Run only after the live test window is authorized.
- [ ] T-final — Run all 21 acceptance workloads and the Studio check through one qualifying build. Archive raw evidence and verify the active physical memory accounting.
