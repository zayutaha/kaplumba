# Tasks

- [x] T1 — Luna read the decode/prefill profiler gates and report semantics in `crates/engine/src/decode_profile.rs`, `crates/engine/src/model.rs`, and tests. No model request, service contact, build, test, or code edit. Report: `t1_profile_audit.md`; coordinator handover in `implementation_notes.md`. Commit: `cea78606`.
- [ ] T2 — Coordinator uses the supported switches to capture one sampled decode profile and one cold-prefill profile on the exact current 8 GiB service; record identity, prompt, sampler, cache state, instrumentation and memory limits. Test: inspect logs for intended profile sections and matching identity.
- [ ] T3 — Interpret profiles against the unprofiled baseline and recommend separate focused decode/prefill implementation specs. Test: every recommendation cites observed cost and source path; no inferred speedup.
- [ ] T4 — Restore the original service and verify Studio, model/build/KV identity, 8 GiB cap, and memory pressure. Test: `/status`, gateway smoke, and process/port check.
