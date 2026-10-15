# Handover

## 2026-10-15 — D1

- User explicitly requested a spec for the five reviewed options. Earlier certified-skipping proposal was rejected; no implementation was authorized or performed here.
- Source evidence: `spec/alu-decode-tgs-audit/findings.md` final T3/T4 section records existing scalar QKV extraction and synthetic ~4.2–4.8% gains, with end-to-end acceptance outstanding. Do not present this as new code to write or established application speedup.
- `crates/engine/src/generate.rs:992` selects device sampling; `:1021` defines pipelining eligibility. Existing diagnostics and `KAPLUMBA_NO_PIPELINE` can disable it. Audit current chat routing before recommending GPU sampling work.
- `crates/kernels/src/encoder.rs:228` sets deferred rolling to 350. Larger batching is already implemented; remaining benefit needs a timeline.
- `spec/chat-16k-stall/implementation_notes.md:319` onward records multi-turn recovery to ~12.5–13.6 tok/s. Residency is an audit/conditional fix, not a guaranteed fresh improvement.
- `spec/decode-repetition-regression/tasks.md` records full-vocabulary restoration and remaining correctness/benchmark work. Prior reduced-vocabulary throughput cannot be used as a quality-preserving baseline.
- Apple primary guidance: https://developer.apple.com/videos/play/tech-talks/10580/ and https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy explain register/resource pressure and occupancy. They motivate profiling; they do not predict gains on our kernels.
- All measurements cited above are historical repository evidence, not experiments performed in this task. No runtime test coverage is claimed. Specification review checks scope, mappings, conditional gates and whitespace.
- Unrelated modified files in repetition-regression and prefill research were present at start. Stage only this spec folder.
