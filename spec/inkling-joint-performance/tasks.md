# Tasks

- [x] T1 — Luna wrote `feasibility.md` and handover findings. Cross-checked numeric bounds against recorded results and source. Whitespace checks passed. No model loads, live traffic or product edits. Report commit `b5fc4aa9`.
- [ ] T2 — After reviewing T1, name the source files, exactness gates and fail-first experiments in focused specs. Probe candidates one at a time, recording joint speed and memory results.
  - [ ] T2a — Luna adds diagnostic route records in isolated Splash `runtime/model/ExpertStore.cpp`. Compile against the shipped Metal library and exercise trace off/on on `expert_store_test`. Validate events, inject a bad event to prove the validator detects it, then rerun the clean fixture. Preserve the patch and evidence in this spec folder. No model load.
  - [ ] T2b — Use the isolated engine in a one-model window to capture and replay per-request data. Score observed and counterfactual residency, late loads, sampled yield and aligned memory. Run only after the live test window is authorized.
- [ ] T-final — Run all 21 acceptance workloads and the Studio check through one qualifying build. Archive raw evidence and verify the active physical memory accounting.
