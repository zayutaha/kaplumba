# Chat decode profiling — preparation, measurements pending

User authorized actual-chat profiling and a controlled baseline after reporting no speedup. No model was loaded in this pass: `scripts/gpuq status` reported 0.9 GiB unused, then 0.3 GiB, with no live model lock. Both are below the repository's 14 GiB gate. Asked user to free memory; do not kill their processes or bypass the gate.

## Source findings

- `crates/engine/src/chat.rs:408`: default temperature 1, top-k 64, top-p 0.95 selects device sampling and pipelined decode unless `KAPLUMBA_NO_PIPELINE` is present. No missing GPU sampling implementation was found in the ordinary chat branch.
- `crates/engine/src/model.rs:4454`: GPU decode profiling and either decode-profile mode force synchronization and disable deferred sparse embedding. Profiled throughput is not production throughput, even in `step` mode.
- `crates/engine/src/model.rs:4467` overrides the general decode dispatch limit for deferred sparse steps. `crates/kernels/src/encoder.rs:228` currently defines this limit as **100**, not the 350 asserted by the earlier spec. Changing `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER` does not change this steady-state path. No inference that 100 is slower is supported yet.
- `crates/engine/src/chat.rs:509` exposes existing `KAPLUMBA_TOKEN_TIMING` encode/wait observations without enabling the synchronized GPU profiler. It still adds logging overhead; bracket it with uninstrumented runs. Encode and wait overlap with other work and must not simply be added as independent GPU costs.
- `crates/cli/src/paste.rs`: piped lines are separate turns, so redirected input exercises real ChatSession routing reproducibly.

## Frozen workload and commands

Use `chat-profile-input.txt`, three turns capped at 256 output tokens each. Record early EOS and actual counts; compare identical output/token sequences, not only equal caps. Defaults are explicitly fixed below. Run greedy separately with temperature 0 if sampling outputs diverge. This short-context workload does not satisfy long-context acceptance.

Before **each** invocation: `scripts/gpuq status`; only proceed with at least 14 GiB unused and no competing model. Exit 75 means defer. Build once before measurements; hash the resulting binary and checkpoint shards before accepting a baseline. Keep the same binary for all instrumentation comparisons.

```sh
cargo build --release -p kaplumba-cli
scripts/gpuq status
scripts/gpuq try -- /usr/bin/time -l ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-repacked" --chat \
  --seed 7 --temperature 1 --top-k 64 --top-p 0.95 --max-new-tokens 256 \
  < spec/decode-five-paths/evidence/chat-profile-input.txt > /tmp/kaplumba-chat-A1.log 2>&1
```

Repeat baseline A1/A2/A3 to estimate noise. Then interleave uninstrumented A with B using `env KAPLUMBA_TOKEN_TIMING=1` before the binary, writing separate logs. Finally bracket a kernel-attribution run using `env KAPLUMBA_DECODE_PROFILE=kernel` with A runs. Keep profiler flags absent from A; record inherited `KAPLUMBA_*` overrides before running. Repeat the uninstrumented workload without `--chat` to verify automatic chat entry. Record per-turn/session tok/s, TTFT, generated count, physical footprint from time, and swap before/after. Report medians and min/max across replicates; reject runs affected by paging or changed output lengths.

Only after attribution, choose one intervention and interleave reference/candidate runs. The synchronized kernel table supplies relative attribution hypotheses; require production-path timing to confirm any gain. No speedup or bottleneck has been measured here.

## Preparation fingerprints

- Source HEAD: `8de196f`; existing release binary SHA-256: `df5da2f1d0d157caf1b6d0855a2db8d6c35ffcfbaf567d15b9b81a62b6b26fe9`. Rebuild/hash before baseline to establish source correspondence.
- Checkpoint config SHA-256: `2c1166d457ce92b770217f0dc3ac0e4f5f163dbcafa8b2d7831ed847871e9627`.
- Generation config SHA-256: `ac8409fab7a6b0cfbbaad252ac672c1e543f1ffe51093b1fceafc50826efc607`.
- Full shard hashing and runtime measurements pending; these config hashes alone do not pin the checkpoint.
