# Tasks: checkpoint startup verification cache and 32k default

- [x] **T1 — Add versioned file-identity cache for manifest verification**
  - Files: `crates/engine/src/repack_manifest.rs` and focused unit tests.
  - Intent: cache previously verified destination digests under the Kaplumba
    user cache, keyed by canonical model path and manifest digest; retain full
    cryptographic verification for cache misses and identity changes.
  - Verify: `cargo test -p kaplumba-engine --lib repack_manifest::tests::`
    passed (10 tests). Cold cache hashed 14 bytes, warm cache hashed 0, content
    mutation failed verification, malformed cache and blocked cache directory
    fell back to full hashing. Sabotage changed cache version recognition; the
    warm test failed at `assert!(warm.cache_hit)` as expected. Commit:
    `471bc05f59e4c0ae1aaf7be155e611dbbed0c921`.

- [x] **T2 — Prove stale-cache and concurrent-change behavior**
  - Files: repack manifest tests and cache implementation only as required by
    observed failures.
  - Intent: cover same-size content edits with restored mtime, ctime/inode
    changes, sidecar/manifest edits, cache path isolation, and mutation during
    the cold hash.
  - Verify: `cargo test -p kaplumba-engine --lib
    repack_manifest::tests::` passed (15 tests). Covered same-size edits with
    restored mtime, inode replacement, added/removed/symlinked entries, root
    isolation, manifest sidecar mismatch, corrupt cache, failed cache writes,
    and mutation after the cold hash. Sabotaging the identity comparison made
    the inode replacement test fail at `assert!(!replaced.cache_hit)`. Commit:
    `5718c91c51bd8425db78fa1c3db4b86426dc3302`.

- [x] **T3 — Report checkpoint verification phase and timing**
  - Files: `crates/engine/src/safetensors.rs`, `crates/cli/src/main.rs`, focused
    output tests, and notes.
  - Intent: tell users whether the 20 GB cold scan or a metadata cache hit is in
    progress, then report elapsed time and bytes hashed before model loading.
  - Verify: focused cold/cache phase and output-summary tests passed. Deliberate
    phase mislabeling caused the cold test to fail (`CacheHit` observed instead
    of `FullHash`). Commit: `09ae163d8de1e58808a1c951fe96d621a3974c21`.
    Real-checkpoint timing remains for T5.

- [x] **T4 — Set 32k as default for all >=4 bpw routes**
  - Files: `crates/engine/src/generate.rs`, `crates/cli/src/args.rs`, focused
    engine/CLI/server policy tests, this spec.
  - Intent: change the existing >=4 bpw default from 16k to 32k while retaining
    the 3 bpw 32k default, lower environment overrides, metadata clamp, and hard
    ceiling.
  - Verify: engine policy/override and CLI help tests passed for 3, 4, 4.5,
    and 8 bpw, lower/high/invalid override parsing, and metadata clamp. CLI and
    server crates compiled. Deliberately lowered the constant to 16k; the
    policy test failed (`16384` vs `32768`). Commit:
    `6c008469d71f9521dbb5e67fd5c8ff364316a8c2`. Full admission/runtime proof
    remains T5.

- [ ] **T5 — Verify 32k runtime capacity and close acceptance**
  - Files: focused KV/admission/CLI tests, model evidence, and implementation
    notes.
  - Intent: prove context growth can reach 32k under the new default and report
    actual forced-chat memory/swap behavior and shared-prefix token identity.
  - Verify: unit boundaries and cache growth/transition; one `scripts/gpuq try`
    full-model run with `/usr/bin/time -l`, `vm.swapusage`, `top`, exact 200-token
    short output comparison and a prompt reaching the 32k boundary; cold/warm
    verification timing; no concurrent model process.
