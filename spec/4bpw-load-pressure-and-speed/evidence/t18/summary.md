# T18 final integration and verdict

No speed route was promoted. T14 fused QKV was bit-exact but +0.99% decode;
T15 Direct-A gave +8.50% long-prefill throughput but failed the hot-page-lock
gate by 57,819,136 B; T16 found 17.02% attention kernel-own share but no
bit-identical faster candidate; T17 found no new exact decode mechanism. The
production routes/defaults remain in place. T16 changes only attribution labels
and adds an ignored full-model profile harness.

Focused validation passed:

- `cargo test --release -p kaplumba-engine --lib admission::tests:: -- --test-threads=1`: 15 passed, 1 ignored.
- `cargo test --release -p kaplumba-cli --bin kaplumba -- --test-threads=1`: 25 passed.
- `cargo test --release -p kaplumba-server --lib -- --test-threads=1`: 36 passed, including the force-load worker policy test.
- `cargo test --release -p kaplumba-engine --test k4_long_history_attention_profile --no-run`: compiled.
- Evidence validator mutation fixtures passed; historical evidence validation found consistency and warned that the root trace lacks T3a lifecycle markers, so it is not new T3c acceptance proof.

Acceptance status:

- **AC1 fail:** T9 measured 73,924,608 B new swap-outs for candidate and
  101,318,656 B for baseline; pressure reached 6%. The requested 20k peak
  exceeded physical memory by 293,856,316 B before reserve.
- **AC2 inconsistent:** T9's first candidate load left 57,819,136 B unlocked;
  T9 baseline and the later T16 profile run pinned all 16,059,351,040 eligible
  bytes. Do not claim deterministic all-pages pinning.
- **AC3 partial:** hot backing, alias deduplication and host-supply uncertainty
  are accounted for, but a reliable Metal-inclusive process peak remains
  unmeasured.
- **AC4 fail:** no speed candidate is promoted under exact-output, repeated
  gain and hot-lock requirements. The best prefill gain remains test-only.
- **AC5 pass:** negative candidate results, mutation evidence, test commands,
  raw logs, and per-task commits are preserved.

Forced loading now proceeds past the OS estimate and reports a warning as the
user requested. The force policy does not repair swap growth or establish a
memory fit. This workstream's tasks and verdict are complete; the original swap
and speed outcomes remain unmet rather than being reported as fixed.
