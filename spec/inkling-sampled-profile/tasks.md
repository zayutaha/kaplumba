# Tasks

- [x] T1 — Luna read the decode/prefill profiler gates and report semantics in `crates/engine/src/decode_profile.rs`, `crates/engine/src/model.rs`, and tests. No model request, service contact, build, test, or code edit. Report: `t1_profile_audit.md`; coordinator handover in `implementation_notes.md`. Commit: `cea78606`.
- [x] T2 — Coordinator attempted `KAPLUMBA_DECODE_TIMELINE=1` on one 256-token sampled Studio request and `KAPLUMBA_GPU_PROFILE=1` on one 7,892-token cold Studio prompt, retaining exact identity/settings. Neither report was emitted; `strings` found no profiler names in the installed binary. Negative evidence and restore proof: `evidence/native-server-profile-attempt-2026-11-28.md`. Commit: pending.
- [ ] T3 — Interpret profiles against the unprofiled baseline and recommend separate focused decode/prefill implementation specs. Test: every recommendation cites observed cost and source path; no inferred speedup.
- [ ] T4 — Restore the original service and verify Studio, model/build/KV identity, 8 GiB cap, and memory pressure. Test: `/status`, gateway smoke, and process/port check.
