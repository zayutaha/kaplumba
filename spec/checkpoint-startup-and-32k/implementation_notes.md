# Implementation notes

Implementation is in progress. T1 is complete and committed; subsequent tasks
remain open.

## T5c — restore forced interactive chat

- Commit: `28dd24e7c2a511ec2605e66da6e53ac68fa1fcdb`.
- User clarified that 32k chat should work even when the admission estimate
  predicts swap. Restored `arguments.chat` as the CLI's force-load request.
- This applies to interactive chat at its effective context (32k by default);
  normal CLI generation and server routes retain admission. The engine's
  explicit `KAPLUMBA_FORCE_LOAD=1` remains available.
- Non-model checks: CLI binary test target compiled; the focused engine test
  for caller/environment force-load semantics passed. No model was loaded.
- The prior 32k boundary attempt increased swap from 3.64 GB to 4.57 GB and was
  interrupted. Future forced runtime evidence must record system pressure and
  swap; it remains pending.

## T5a — chat admission policy

- Commit: `dfcdcf03b97950ea1c6868afa34d07c303e38d5b`.
- Changed the CLI to call `TextModel::load_from_dir`, which requests ordinary
  admission. The engine's existing `KAPLUMBA_FORCE_LOAD=1` override remains
  active through `load_from_dir_with_force_load(..., false)`.
- User selected this behavior after a 32k prefill run raised system swap from
  3.64 GB to 4.57 GB. The run was interrupted; no completed 32k runtime result
  is claimed. User explicitly said not to load the model for this change.
- Checks: `cargo test -p kaplumba-cli --bin kaplumba --no-run` compiled the CLI;
  `cargo test -p kaplumba-engine --lib
  admission::tests::caller_force_load_is_independent_of_environment_value
  -- --exact` passed. These checks do not load a model.
- Sensitivity check: temporarily removed the caller-requested force condition;
  the focused policy test failed at `force_load_enabled_for(None, true)`, then
  passed after restoring the implementation.
- Runtime capacity and token identity remain T5b and must only be attempted if
  normal admission permits the run.

## Discovery

- CLI prints `loading ...` before `TextModel::load_from_dir_with_force_load`.
- Loader acquires the process-wide GPU lock, then `inspect_model_dir` runs.
- For column-major 4 bpw, `inspect_model_dir` calls
  `preflight_column_major_manifest`; `repack_manifest::load_and_verify` invokes
  `inventory_files`, whose `hash_file` reads and BLAKE3-hashes every checkpoint
  file using an 8 MiB buffer. The installed repacked checkpoint is
  20,041,212,740 B. This accounts for the silent pre-load delay on an
  uncontended launch. Lock contention is separately announced and queued.
- `model_context_limit` and CLI/server consumers already share one helper. The
  configured hard ceiling is 32,768. `default_context_limit_for_bpw` currently
  returns 16,384 for every `bits >= 4.0`; `KAPLUMBA_CONTEXT_LIMIT=32768` already
  opts into 32k. Model metadata declares 262,144 positions, so the 32k global
  ceiling remains binding.
- User selected a persistent identity cache with cold/full hash fallback and
  visible status; accepted the cache's stated limitation for intentional
  same-metadata content replacement; confirmed 32k for all routes and all
  rates currently grouped as `>=4.0`. User clarified that interactive chat
  should force-load at 32k even when this causes swap. User explicitly
  prohibited another model load during the current change.

## T1 — persistent verification cache

- Commit: `471bc05f59e4c0ae1aaf7be155e611dbbed0c921`.
- Added versioned JSON cache records keyed by canonical root + manifest digest.
  Each record stores sorted manifest file digests and Unix device, inode,
  size, mtime sec/nsec, and ctime sec/nsec. Warm hits still read and validate
  the manifest/sidecar and enumerate checkpoint files; payload bytes are not
  read. Misses hash all files with the existing BLAKE3 path and only cache if
  the identity snapshot is unchanged during the hash.
- Cache writes use a unique create-new temporary sibling, `sync_all`, and
  rename. Unreadable/malformed records and cache write errors do not bypass
  full verification. No cache root is available if neither `KAPLUMBA_HOME`
  nor `HOME` is set; this safely disables warm hits.
- Focused command: `cargo test -p kaplumba-engine --lib
  repack_manifest::tests::`. Result: 10 passed. The fixture cold pass hashed
  14 bytes; warm pass hashed 0. Same-size payload mutation was rejected;
  malformed cache and a cache path blocked by a regular file both performed
  full verification successfully.
- Required sabotage: changed the cache version comparison to `u32::MAX`, then
  ran `cargo test -p kaplumba-engine --lib
  repack_manifest::tests::verification_cache_hashes_cold_hits_warm_and_rehashes_changed_payload
  -- --exact`. It failed with `assertion failed: warm.cache_hit`. Restored the
  comparison and reran all 10 focused tests successfully.
- Remaining coverage is assigned to T2: added/removed/symlink entries, restored
  timestamps, file replacement, manifest/cache isolation, and concurrent
  mutation. No large-checkpoint cold/warm timing has been collected yet.

## T2 — stale cache and mutation checks

- Commit: `5718c91c51bd8425db78fa1c3db4b86426dc3302`.
- Added fail-closed cases for added/removed/symlinked files, same-size payload
  edits with original mtime restored (ctime detects the edit), same-content
  inode replacement (rehashes), and separate cache keys for separate roots.
  Existing manifest sidecar test covers manifest edits; prior T1 tests cover
  malformed cache and cache write failure.
- Added a private post-hash test hook to mutate the checkpoint before the
  post-hash identity snapshot. A same-size content replacement in this window
  returns `checkpoint files changed while their contents were being verified`
  and does not write a cache entry.
- Focused suite: `cargo test -p kaplumba-engine --lib
  repack_manifest::tests::` — 15 passed. First race test used a different-size
  payload and correctly failed earlier with `checkpoint file size changed`;
  changed it to a same-size payload to directly exercise the before/after
  identity comparison.
- Required sabotage: replaced identity equality with an unconditional true,
  then ran `cargo test -p kaplumba-engine --lib
  repack_manifest::tests::cache_misses_when_manifest_file_inode_is_replaced
  -- --exact`. It failed at `assert!(!replaced.cache_hit)`. Restored exact
  identity equality and reran all 15 focused tests successfully.

## T3 — verification progress and timing

- Commit: `09ae163d8de1e58808a1c951fe96d621a3974c21`.
- Added a phase callback to the manifest verifier. It reports `FullHash` before
  reading checkpoint payloads on a miss and `CacheHit` only after complete file
  identity validation. The safetensors preflight prints phase, then completion
  mode, payload bytes hashed, and elapsed seconds; on errors it prints elapsed
  time before returning the manifest error.
- CLI and server pre-load labels now say `preparing` so the earlier message
  cannot imply payload loading is underway while manifest verification runs.
- Output formatter test covers full-hash and cache-hit summaries. Focused cache
  tests assert the emitted phase for cold and warm verification. Sabotaging the
  full-hash event to `CacheHit` failed the cold assertion with
  `[CacheHit]` vs `[FullHash]`; restored and reran the suite (15 cache tests
  and 1 summary test passed).
- Real checkpoint cold/warm time and CLI integration output remain to be
  collected under T5.

## T4 — 32k default across shared routes

- Commit: `6c008469d71f9521dbb5e67fd5c8ff364316a8c2`.
- Changed `DEFAULT_4BPW_CONTEXT_LIMIT` from 16,384 to 32,768. Since all model
  loading routes call the shared `model_context_limit`, CLI, chat, and server
  resolve the same effective context. Lower `KAPLUMBA_CONTEXT_LIMIT` values,
  metadata clamp, and the 32,768 hard ceiling remain active. Normal admission
  code was not changed.
- CLI help now formats its defaults from the engine constants.
- Engine policy tests cover 3/4/4.5/8 bpw, default and metadata clamp, valid
  lower overrides (64/16,384), 32k, malformed override fallback, and parser
  min/max. CLI help test confirms both rates advertise 32,768. CLI and server
  test targets compiled successfully.
- Required sabotage: set the 4+ bpw constant to 16,384 and ran the focused
  policy test. It failed with `left: 16384, right: 32768`. Restored 32,768 and
  reran policy, override-boundary, and help tests successfully.
- Admission and actual 32k capacity remain to be measured under T5; the prior
  spec's 16k-default text is superseded only for this default by this spec.
