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

- [x] **T5a — Route interactive chat through normal admission**
  - Files: `crates/cli/src/main.rs`, `spec/checkpoint-startup-and-32k/`.
  - Intent: remove chat's implicit force-load request while preserving the
    explicit `KAPLUMBA_FORCE_LOAD=1` override in the engine.
  - Verify: `cargo test -p kaplumba-cli --bin kaplumba --no-run` compiled the
    CLI; `cargo test -p kaplumba-engine --lib
    admission::tests::caller_force_load_is_independent_of_environment_value
    -- --exact` passed. Sabotaging caller-request handling made that test fail.
    No model was loaded. Commit: `dfcdcf03b97950ea1c6868afa34d07c303e38d5b`.

- [x] **T5c — Restore forced chat loading for 32k**
  - Files: `crates/cli/src/main.rs`, this spec, and implementation notes.
  - Intent: honor the user's clarification that interactive 32k chat should
    proceed even when the admission estimate predicts swap.
  - Verify: CLI binary test target compiled; focused engine force-load policy
    test passed. No model was loaded. Commit:
    `28dd24e7c2a511ec2605e66da6e53ac68fa1fcdb`.

- [ ] **T5b — Verify forced 32k runtime and record swap behavior**
  - Files: focused KV/admission/CLI tests, model evidence, and implementation
    notes.
  - Intent: prove context growth and shared-prefix output and record actual
    swap/system memory behavior in a later forced chat run.
  - Verify: unit boundaries and cache growth/transition; non-model admission
    tests now. A future `scripts/gpuq try` run records `/usr/bin/time -l`,
    `vm.swapusage`, `top`, exact 200-token short
    output comparison, 32k boundary, and cold/warm verification timing. No
    model load is part of the current user authorization.
