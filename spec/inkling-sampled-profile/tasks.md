# Tasks

- [x] T1 — Luna read the decode/prefill profiler gates and report semantics in `crates/engine/src/decode_profile.rs`, `crates/engine/src/model.rs`, and tests. No model request, service contact, build, test, or code edit. Report: `t1_profile_audit.md`; coordinator handover in `implementation_notes.md`. Commit: `cea78606`.
- [ ] T2 — Use the prebuilt source-matched `decode-profile` harness from `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src` for one sampled decode and one 8K prefill attribution run. Save exact token prompt files before stopping Studio; keep BF16 KV and 8G expert cache, one process at a time, and monitor the 18 GiB process limit.
- [ ] T3 — Interpret dispatch tables against unprofiled Studio measurements and recommend focused follow-up specs without claiming unmeasured speedups.
- [ ] T4 — Restore the original uninstrumented 8 GiB service after direct profiling; verify same model/build/KV, Studio health, memory pressure, and no port 3000 listener.
