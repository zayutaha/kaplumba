# Tasks

- [x] T1 — Luna read the decode/prefill profiler gates and report semantics in `crates/engine/src/decode_profile.rs`, `crates/engine/src/model.rs`, and tests. No model request, service contact, build, test, or code edit. Report: `t1_profile_audit.md`; coordinator handover in `implementation_notes.md`. Commit: `cea78606`.
- [x] T2 — Ran the source-matched `decode-profile` harness for sampled decode (55-token prompt, 8 cycles) and cold 8,189-token prefill; BF16 KV, fp32 state, 8 GiB expert cap, one model process at a time. Peak footprints were 13,587,254,704 and 15,189,069,304 bytes. Full tables and commands: `evidence/direct-harness-profile-2026-11-29.md` and adjacent logs. Commit: `e706dd93`.
- [x] T3 — Interpreted dispatch tables against unprofiled Studio measurements; identified M8/M32 MoE gate/up and down kernels as the highest-value follow-up, without claiming an unmeasured speedup. Recommendation: `evidence/t3_assessment-2026-11-28.md`. Commit: pending.
- [ ] T4 — Restore the original uninstrumented 8 GiB service after direct profiling; verify same model/build/KV, Studio health, memory pressure, and no port 3000 listener.
