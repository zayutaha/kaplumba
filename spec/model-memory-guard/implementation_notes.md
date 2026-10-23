# Handover: model process memory guard

## 2026-10-23 — Authorization and decisions

- User requested a guard before continuing Qwen implementation: monitor the
  model's memory, ignore how much the OS consumes, stop/kill on exceeding 18 GiB.
- User initially narrowed the immediate task to drafting the spec, then
  authorized implementation and testing on Gemma 31B, including a context large
  enough to cross 18 GiB. They clarified “force load the model”; force-load may
  bypass existing host admission for this stress test, never the live guard.
- Interview answers: model PID plus model-owned children; abort generation then
  exit if still over limit; fail closed if live footprint cannot be measured.
- 18 GiB uses the prior agreed binary unit: 18 * 2^30 = 19,327,352,832 bytes.
  Full process footprint includes co-located app overhead; do not invent
  tensor-only accounting by subtracting a startup baseline.
- Policy resolved for this work: add the process guard alongside existing
  host-memory admission; do not remove or weaken admission. Guard decisions use
  only model-process usage and stay active under the existing force-load path.
- Timing/packaging choices are proposals: 100 ms polling, 250 ms maximum sample
  age, 500 ms cleanup grace, external Rust supervisor with a controlled model
  child group. These numbers are not implementation measurements.

## Existing source facts and constraints

- Baseline HEAD at drafting: `fc88137fb013f85ad767a458e224f840c94a8ac6`.
- Existing unrelated dirty files: CLI args; engine admission/model; attention
  prefill and weight-residency tests; K4 prefill shader; server API/assets/worker;
  `spec/4bpw-long-context-ttft` notes/tasks. `scratch/` and prefill research files
  are untracked. Preserve all; future work needs an isolated worktree/target.
- `crates/engine/src/model.rs:5115-5134`: production loader enters the engine's
  GPU lock before inspection; `:5160-5221` uses host admission/force-load for
  >=4 bpw; actual mappings/Metal creation occur afterward. This is a pre-load
  forecast, not the requested continuous process-footprint enforcement.
- `crates/engine/src/admission.rs:150-159`: force-load bypasses forecast checks.
  A live model cap must not inherit that bypass. No admission changes made.
- `crates/cli/src/main.rs:34-51`: CLI preserves busy exit 75; `:120` loads model
  into the containing process. Keep the GPU scheduling outcome distinct.
- `crates/server/src/worker.rs:1-5`: model/Metal are non-Send owner-thread state.
  Server model state currently shares the containing app PID, so its whole
  process footprint counts unless a separate architecture is later requested.
- `crates/engine/src/chat.rs:856-934`: chat exposes cancellation checks; other
  load/generate/chunk paths must be audited before claiming continuous abort.
- `crates/engine/src/gpu_lock.rs:25-30`: kernel releases flock on FD/process
  death. Supervisor must not take the same lock around the child; an earlier
  wrapper lock deadlocked the engine. Preserve existing one-model enforcement.
- `crates/engine/src/metrics.rs:93-103,135-155`: existing `measure_rss` uses
  `ru_maxrss`; comments document prior incorrect `task_info` layout attempts.
  Neither is the live footprint source for this guard.
- `Cargo.lock:1123-1124`: libc version 0.2.189. Local source
  `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/libc-0.2.189/src/unix/bsd/apple/mod.rs:1065-1104`
  defines `rusage_info_v4`, including current footprint, process start time,
  lifetime max and interval max. `:4007` defines `RUSAGE_INFO_V4`; `:5023`
  declares `proc_pid_rusage`. Bindings being present is not a runtime proof;
  SDK compatibility, linking and CPU/Metal charging remain T1 validation.

## Primary source and measurement decisions

- [Apple WWDC22, current and peak footprint](https://developer.apple.com/videos/play/wwdc2022/10106/?time=427)
  demonstrates `proc_pid_rusage` for a PID and physical-footprint fields. Prefer
  this supported interface with an explicitly matching versioned libc struct;
  do not revive guessed Mach task-info offsets.
- [Apple rusage_info_v4](https://developer.apple.com/documentation/kernel/rusage_info_v4)
  lists `ri_phys_footprint`, process timestamps and lifetime/interval peak fields.
- Process sums are conservative charges and samples are sequential. Do not sum
  lifetime peaks as though they happened simultaneously, or compare a complete
  tree sum to `/usr/bin/time -l` for only its root. Validate the single-PID peak
  independently and verify owned-child enforcement separately.
- Polling cannot guarantee never exceeding a byte threshold. Record observed
  overshoot/sample gaps. A process-local cap also cannot guarantee no system
  swap/OOM when other apps fill the machine; host consumption is outside its
  trigger by user request.

## T1 — Live macOS sampler

- Added workspace package `kaplumba-memory-guard`; `platform::sample_process`
  calls the existing libc `proc_pid_rusage` binding with V4, validates PID and
  UUID/start-time identity, and returns current bytes plus distinct per-process
  lifetime/interval peaks. Non-macOS and query failures return errors, never 0.
- Tests: current PID identity/positive bytes/lifetime>=current; invalid PID and
  kernel-rejected PID; 32 MiB touched shared Metal buffer must increase process
  footprint by >=16 MiB. Command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-memory-guard`.
  Result: 3 passed. `cargo fmt --package kaplumba-memory-guard -- --check` passed.
- Active-path mutation changed `current_bytes` from `ri_phys_footprint` to 0.
  Exact test failed with `assertion failed: sample.current_bytes > 0`; restored
  and reran all three tests successfully. A first exact filter omitted the Rust
  module path, ran zero tests, and was discarded; use the full test name when
  invoking `--exact`.
- This validates live CPU and touched Metal charging on this OS. It does not
  validate cross-process totals, watchdog timing, or actual model memory.

## T2 — Budget and deadline policy

- Added `GuardPolicy`, bounded `PolicyConfig` (production hard ceiling cannot
  be raised), unique-PID checked current-footprint aggregate, and monotonic
  sample/trip/unload/recovery states. Host memory is not an input.
- Recovery only occurs after explicit unload and a later under-limit sample
  newer than unload. Breach latches; lower readings alone never resume work.
  Stale delivery and excess complete-sample gaps trip even if the new reading
  is currently under limit. Initial telemetry failure refuses model loading.
- Focused command: `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-memory-guard`;
  result 19 passed. Package rustfmt check passed.
- Mutations: changed the active monitoring limit comparison `>` to `>=`; the
  equality test failed with `AbortAndUnload` vs `Continue`. Changed max gap `>`
  to `>=`; exact-250-ms test failed with `StaleSample` vs `Continue`. Restored
  both; all 19 tests passed. No model/GPU load occurred in T2.

## Implementation hazards to carry forward

- Do not release/reap root identity before killing its dedicated group. A raw
  PID check followed by a signal can race PID reuse; validate ownership and
  macOS group semantics before trusting forced termination.
- A supervisor needs correct interactive terminal and signal forwarding. No
  group kill may include the invoking shell. Worker helpers must not detach or
  escape registration/group membership.
- Measurement or logging must not stall enforcement. Bound IPC/records; keep
  kill independent of stderr, client buffers and owner-thread GPU waits.
- A dropped watchdog must stop model execution. A worker/control flag without
  a live handshake cannot serve as a production bypass.
- A recovered lower sample alone does not mean work can resume. The request
  stays aborted; require safe unload and explicit reload. Model owner performs
  Metal teardown; watchdog threads/processes never drop non-Send objects.
- Full-model tests are last. First exercise actual paths with small allocations
  and a lower ceiling, including deliberate corruption of metric/child/kill
  branches. Do not fill this 24 GiB machine to test an 18 GiB boundary.
- The user's Qwen files are in Downloads and its n-gram download is ongoing.
  No weights/downloads are moved, opened for inference or altered by this draft.

## Current validation and next step

- Files created in required order: `spec.md`, `plan.md`, `tasks.md`, then this
  file. Current work is documentation only; future runtime/evidence paths in
  the plan do not exist yet and no implementation task is complete.
- Document consistency checks passed for required sections, local links,
  R1-R10 mapping, D0/T0-T11 references, final newlines and exact cap arithmetic.
  Staged `git diff --cached --check` passed; only these four documents are staged.
  These are document checks only; no runtime/mutation/coverage evidence exists.
- This section records the original draft baseline. D1 below amends the design
  and records implementation authorization; subsequent notes supersede the
  original “draft only” status above.

## D1 — Reject external process-group supervisor

- The first uncommitted T3 experiment spawned a model worker in a dedicated
  process group and used `kill(-pgid, SIGKILL)`. On macOS, the fixture printed
  valid-looking identity diagnostics: supervisor PID 24445, own pgrp 24419,
  child PID/pgrp 24450, UID/EUID 501, `kill(-pgid, 0)` and `kill(pid, 0)` both
  succeeded. The actual `kill(-pgid, SIGKILL)` returned EPERM. All three group
  signaling/wait tests failed with `Operation not permitted`.
- Because process-group signaling cannot be relied on in this environment,
  discard the external supervisor executable/bootstrap, group ownership and
  terminal handoff. Do not use this path for model loading or claim safe kill.
- Revised architecture: in-process monitor thread samples its own process,
  latches abort/fail-closed state, requests owner-thread unload, then SIGKILLs
  its own PID after grace if still over limit or if telemetry/cleanup cannot be
  confirmed. `TextModel`'s lease is the final field so it is released after
  model fields. Any future model-memory helper must be owned by a `Child` handle
  and added to aggregate sampling before allocation; current Gemma does not
  launch such a helper.
- User explicitly asked to force-load Gemma for the >18 GiB test. The force-load
  path remains unrelated to the 18 GiB guard decision and does not disable it.
- No Gemma run has occurred. Continue to serialize model loads with `gpuq` and
  explicitly confirm the one-model process status before testing.

## T3 — In-process monitor runtime

- Added `crates/memory-guard/src/runtime.rs`. `start_guard` samples the current
  PID synchronously before starting a monitor thread; invalid/stale/over-limit
  initial telemetry prevents execution. The thread polls at 100 ms and applies
  the tested policy. A `GuardLease` exposes sticky status and safe-point checks;
  drop acknowledges unload and joins the monitor. If grace expires without a
  fresh under-cap post-unload sample, the monitor sends SIGKILL to its own PID.
- Subprocess integration test configures cap as its measured baseline +2 MiB,
  starts the actual monitor, touches 128 MiB, and asserts child termination by
  SIGKILL while the parent remains alive. Command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-memory-guard -- --test-threads=1`;
  result 20 passed. `cargo fmt --package kaplumba-memory-guard` and
  `git diff --check` passed.
- Active kill-path mutation changed the actual self-signal from SIGKILL to
  SIGTERM. The subprocess test failed with `signal: 15 (SIGTERM)` where signal 9
  was required; restored and all 20 tests passed serially.
- One parallel test-suite run failed `lifetime_peak_bytes >= current_bytes`
  while the Metal fixture was allocating in parallel in the same test process.
  The exact test in isolation passed and a serial full run passed. This assertion
  may be sensitive to concurrently changing process footprint; avoid parallel
  execution for guard tests until the sampler test contract is revisited.
- No production engine/CLI/server call site is attached yet; that is T5-T8.
  No model/GPU load occurred during T3.

## T5 — Engine loader and generation lease integration

- Added the `kaplumba-memory-guard` engine dependency. `load_from_dir_with_force_load`
  now arms a production 18 GiB lease before GPU-lock acquisition, checkpoint
  inspection, mappings and Metal allocations. The force-load option only changes
  existing host admission; it does not change the guard config.
- Passed the same lease through construction into the final `TextModel` field.
  Rust drops model fields before this last field; `GuardLease::drop` therefore
  acknowledges unload after Metal/model state is released. Public constructors
  also arm a lease; the production loader uses an internal constructor to avoid
  a duplicate monitor.
- Added guard checks at loader stages and before direct forwards, subsequent
  prefill chunks, pipelined decode steps, hidden-state chunks, and generation
  loops. Monitor enforcement itself remains independent of these safe points.
- Validation: `cargo fmt --package kaplumba-engine -- --check` passed;
  `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-engine --no-run`
  compiled all engine test targets; focused `exposes_engine_name` passed (one
  test). Existing compiler warnings are unrelated kernel/objc dead-code and
  cfg warnings. No model was loaded. The actual Gemma loader/generation path is
  reserved for the requested force-load trial and T9.

## T6 — CLI guard failure behavior

- One-shot generation already returns a `GenerationError` wrapping the engine's
  distinct `MemoryGuardAborted` text; `run()` unwinds and drops the model before
  `main` formats the error. Interactive chat previously treated all turn errors
  as recoverable. Added `ChatSession::memory_guard_stopped` and now returns the
  trip error from chat after printing it once, so the caller drops the model
  rather than accepting another turn.
- Validation: `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-cli`;
  25 passed. No model or GPU load occurred. The first run caught a duplicated
  temporary `memory_guard_stopped` method during editing; removed the duplicate
  and reran the package tests successfully.

## T7 — Server owner unload after guard trip

- Added a default `EngineExecutor::stop_worker_after_current_run` hook. The
  model owner now uses `recv_timeout(50 ms)` while idle and checks the hook after
  validation and execution. `KaplumbaChatExecutor` reports its `TextModel`
  guard state. On trip, the worker records `model memory guard stopped the
  worker; reload required`, rejects later requests, exits its owner loop and
  drops the executor/model on the correct thread. A trip during active inference
  is surfaced as a run error before owner teardown.
- Added a fake executor test that latches stop while idle and verifies executor
  Drop, status change and later submit rejection. Focused test passed; full
  `CARGO_TARGET_DIR=/tmp/kaplumba-memory-guard-target cargo test -p kaplumba-server`
  passed 37 tests. No Gemma/model load occurred.
- The one server owner now wakes at most every 50 ms while idle to observe guard
  state. During a run there is no extra per-token worker polling; engine safe
  points check the guard directly.

## T8 — Production loader entrypoint audit

- Repo-wide search `rg -n 'TextModel::(load_from_dir|from_metal_parts|new\\()|Self::from_metal_parts_with_len|load_from_dir_with_force_load' crates --glob '*.rs'`
  found the CLI, server owner, engine examples/tests, and the loader's own
  constructors. All public routes use guarded `load_from_dir*`, `new`, or
  `from_metal_parts*`; the checkpoint path starts one lease before the GPU lock
  and hands it through the private guarded constructor. No separate Gemma model
  loader was found. Force-load changes only host admission. No Qwen backend exists
  yet; its future loader must follow this contract.

## 2026-10-23 — Force-load Gemma stress attempt

- User explicitly changed the repository GPU operating rule: low host available
  memory and swap must not block model loading; always use the engine's
  force-load path. The mandatory per-process 18 GiB guard remains enabled. Updated
  `AGENTS.md` §10.1/§10.2 accordingly. This is an agent workflow rule; it does
  not change the CLI's default host-admission behavior.
- Ran one process through `scripts/gpuq try -- env KAPLUMBA_FORCE_LOAD=1` using
  `/tmp/kaplumba-memory-guard-target/release/kaplumba`, model
  `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`, prompt
  `/tmp/kaplumba-guard-over18.txt` (5,100 repetitions of
  `Explain the theory of relativity. `; 173,400 bytes), one generated token,
  greedy mode. Force admission reported a 32,768-token requested context,
  22.35 GB startup demand and 26.06 GB requested peak; it logged that load may
  cause swap/fail. Checkpoint verification hashed 20,074,492,107 payload bytes;
  model load completed in 38.116 s.
- The model process ran for ~3m42s after startup and exited with shell status
  137 (SIGKILL) during long prefill. `ps` showed ~15.6 GiB RSS at 1m42s;
  `vmmap -summary` at ~3m42s showed 17.4 GiB total resident, including ~1.5 GiB
  dirty and ~985 MiB swapped. Since the runtime does not emit its final sampled
  footprint/reason before self-SIGKILL, status 137 alone cannot distinguish the
  guard from a system OOM kill; no matching entry appeared in the queried
  unified logs. Therefore the requested >18 GiB guard proof is unresolved, not
  passed. `gpuq status` confirmed the model lock was released; after exit the
  machine had 2.5 GiB top-unused and 2,276 MiB swap.
- To make this proof decisive, add a minimal pre-kill diagnostic containing
  decision reason and the last sampled `phys_footprint`, then rerun only with
  an external process sampler or that diagnostic. Do not infer the guard fired
  from SIGKILL alone. The high-pressure attempt caused paging and confirms the
  force-load override works; no speed result was produced.

## T9 — Initial metric validation refinement

- Added `validate_initial_sample` in `crates/memory-guard/src/runtime.rs` so
  synchronous startup applies the same nonzero/identity/aggregate policy checks
  as later monitor samples before spawning the monitor thread. An initial
  reading above the cap still returns `InitialOverLimit` with observed/limit
  bytes. Added tests for invalid zero footprint, initial over-limit, and
  dropping an armed guard without terminating its process.
- Validation: `cargo test -p kaplumba-memory-guard -- --test-threads=1` passed
  23 tests. This closes the initial-sample gap only; T9's remaining fault-path
  and packaged integration work is still pending.
