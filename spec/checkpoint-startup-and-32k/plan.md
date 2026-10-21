# Technical plan: checkpoint startup verification cache and 32k default

## Architecture and data flow

```text
CLI prints verification phase
    -> inspect model metadata and manifest
    -> canonical path + manifest digest select user-cache record
       -> identity set matches: reuse previously verified content digests
       -> cache miss/change: hash every checkpoint file and compare BLAKE3
    -> atomically refresh cache after successful hash
    -> report verification path, byte count, elapsed time
    -> continue through admission, Metal setup, mapping, and pinning
```

The cache is an acceleration record, not a replacement for the manifest. A cold
or invalidated run retains full BLAKE3 verification. Cache hits require an exact
match for the canonical root, manifest digest, complete sorted file set, and
each file's size/device/inode/mtime/ctime. Cache data lives outside the model
directory so it cannot alter the checkpoint inventory. Failed cache I/O falls
back to full verification. Writes use a temporary sibling and atomic rename.

The context default change reuses the existing effective-limit path. The model
metadata clamp, environment override, admission estimator, KV allocation
geometry, CLI, and server already consume `model_context_limit`; update the
single 4 bpw-and-above default and its help/docs, then prove every caller still
uses the same effective value.

## File and module touchpoints

| Path | Current behavior | Intended change |
|---|---|---|
| `crates/engine/src/repack_manifest.rs` | `load_and_verify` hashes every file in the checkpoint tree on each call | Add cache-aware verification outcome, metadata inventory, atomic cache writes, and full-hash fallback |
| `crates/engine/src/safetensors.rs` | Column-major preflight performs full manifest verification before weight loading | Surface hit/miss and verification timing/bytes to the CLI without weakening tensor/layout checks |
| `crates/engine/src/generate.rs` | `bits >= 4` defaults to 16k; max is 32k | Make `bits >= 4` default to 32k and retain the hard max and override |
| `crates/cli/src/args.rs` | Help text advertises 16k default for >=4 bpw | Advertise 32k and keep option semantics unchanged |
| `crates/engine/src/{admission.rs,gpu_cache.rs,model.rs}` | Admission and KV capacity are bounded by effective context | Verify 32k estimate, cache transition, and context clamp; change product behavior only if a test proves an existing blocker |
| `crates/engine/src/{repack_manifest.rs,generate.rs}` tests | Integrity and context policy coverage | Add cache mutation/fallback tests and cross-rate context-boundary cases |
| `crates/cli/src/main.rs`, `crates/server/src/` tests | CLI/server use effective model limit; chat currently passes its mode as a force-load request | Keep chat on normal admission by default and assert 32k is consistently exposed |
| `implementation_notes.md` | Running handover log | Record cold/warm hash timings, cache limitations, context admission, tests, and full-model result |

## Interfaces and cache format

- Versioned JSON cache record with: schema version, canonical model path,
  manifest BLAKE3, sorted entries, and file identity fields `path`, `size`,
  `dev`, `ino`, `mtime_sec`, `mtime_nsec`, `ctime_sec`, `ctime_nsec`.
- Cache root: `$KAPLUMBA_HOME/cache/checkpoint-verification` when
  `KAPLUMBA_HOME` is set; otherwise `$HOME/.kaplumba/cache/checkpoint-verification`.
- Cache filename: BLAKE3 of canonical model path plus manifest digest, with a
  fixed extension. Input paths are never interpolated directly into filenames.
- Manifest and digest sidecar continue to be read and validated each run. Cache
  hit skips rehashing payload files only after file identity validation.
- Cache miss/hit result carries the verified manifest, hit flag, and bytes
  hashed so the inspection layer can report accurate timing.
- Cache writes use create-new temporary files, flush/sync, and atomic rename;
  stale temporary records are ignored.

## Sequencing and dependencies

1. Implement file identity snapshots and cache serialization/invalidation while
   retaining current full verification by default on every miss.
2. Add diagnostic test seams and mutation/failure tests; sabotage a cached
   identity and confirm the focused test fails before restoring it.
3. Integrate cache outcome into column-major checkpoint inspection and report
   verification mode, bytes, duration, and failure phase.
4. Change the 4 bpw-and-above default to 32k, update help and focused tests.
5. Verify admission/KV bounds at 32k and run the required CLI/server checks.
6. Run one serialized model experiment for 32k capacity only when normal
   admission permits; compare shared short-prefix token output and record
   memory/swap and startup cold/warm timings. Do not force-load to satisfy the
   experiment. Update the task log and notes after each committed task.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1–R4 exact cold verification, cache identity, invalidation, atomic fallback | T1, T2 |
| R5 startup status and duration | T3 |
| R6–R7 32k shared default and bound propagation | T4 |
| R8 admission/KV behavior and full-model boundary proof | T5 |

## Risks and fallbacks

- Filesystem identity is not a cryptographic proof against an intentional
  same-metadata replacement. This limitation is accepted for the local trusted
  checkpoint. A mismatch always falls back to cryptographic verification.
- First launch still scans the full payload. The UI must identify that phase;
  repeat launches should avoid the scan.
- If file identity fields are unsupported or unreliable on a platform, disable
  cache hits there and use full hashing.
- A 32k default increases potential KV usage and may make normal admission reject
  more often. Preserve the guard and provide the existing context override.
- The 20 GB model run can swap or fail under current host pressure. Chat must
  use normal admission; keep the explicit environment override opt-in. Serialize
  any approved model run through `scripts/gpuq try`; exit 75 means retry after
  productive non-GPU work.
- If 32k fails admission, report the estimate and refuse before payload mapping.
  Keep the 32k default and do not change KV precision or bypass admission.
