# Implementation notes and per-owner handover

## Coordinator

- Source plan: `/Users/zayaantaha/coding/kaplumba/spec/prefill-800-review/PLAN.md`, commit `78866d7d`.
- User authorized implementation of the reviewed plan on 2026-11-17. Scope is Splash Qwen/MoE, fixed M4 Pro, cold 4,788-token paste, ≤5.985 s target, exact output, no higher peak memory, follow-up unchanged.
- Do not use `gpujob.py`, `modellock.py`, `scripts/gpuq`, or queues. Current repository AGENTS §10 requires direct load, engine-owned lock, nonblocking busy exit 75, and always-on 18 GiB process guard. Historical runner queues and holds a parent lock. Splash already has a validated `ProcessFootprintGuard` in `runtime/engine/ProcessFootprintGuard.hpp`, instantiated in `runtime/main.mm:457`; T0 adds only the missing Splash engine-owned nonblocking GPU lock on Rust engine’s canonical lock path (`$KAPLUMBA_HOME/gpu.lock`, else `$HOME/.kaplumba/gpu.lock`, else its temp fallback); use `SPLASH_FORCE_LOAD=1` where Splash host admission supports force-load, without disabling the live guard. Do not load from the unprotected 681fb7b binary: the control executable must be that source plus only the reviewed T0 lock patch.
- One model/GPU run at a time. T0 and all non-GPU work can be developed/tested without loading a model. Coordinator assigns a single run owner and does not have another agent wait in a queue.
- Separate worktree/build directory per owner; no concurrent writes to same files. No deployment.

## P0 ledger/integration owner

- Before any Splash model run, complete T0. Preserve the historical benchmark evidence; new files append under spec 58 evidence. Confirm prompt and model provenance against frozen run data; no assumed path substitutions.
- T21b (`8619e52`) is accepted under Amendment 5 despite 3/5 faster paste5k pairs. Model delta was median −0.20 s, paste8k −0.29 s, identity and sabotage passed, footprint lower. Re-gate against the frozen accepted baseline as the plan requests.
- Budget handover: do not substitute current Rust/Gemma baseline or model for the Splash target; do not combine the historical numbers between these engines.

## P1 CPU owner

- Existing CPU split's scratch/event contracts and per-format fallback are recorded in spec 58 implementation notes T21b. T21b2 is an untested stash; keep it excluded.
- Preserve fixed-size scratch. Record inclusive wait separately from GPU idle; T21a's release figure included queued GPU work.

## P2 MoE owner

- T10b is NOT STARTED in product. Grouped expert tiles/scratch are per chunk; current multi-source design changes MoE, arena and ExpertStore. Historical T9 model predicts −0.47 s for one tiling over all chunks, explicitly unmeasured. Recompute after tail optimization and on actual routes; do not add overlapping estimates.
- Existing first pipeline submits timed out at 120 s; precompile before the probe. Timeout is not an identity result.

## Independent reviewer

- Read-only. Inspect code diff, lock/guard proof, evidence provenance, sabotage path, math, line citations and gate compliance. Do not edit product sources or trigger model runs.

## Environment / commands

- Review work was documentation-only; no builds, tests, model loads, or benchmarks run in this task.
- Historical Splash `gpujob.py` and `modellock.py` are intentionally not the run path. The model token count is measured from the frozen prompt at runtime; target seconds = count / 800, not a hardcoded 5.985. After T0 the direct binary command must be written down by P0 after inspecting the current server's protocol; busy must return 75 with no wrapper retry or queue.

## P1 static source review (before P0 acceptance)

- Candidate is one knob change on accepted GDN `attn_qkv` only: panel 1024 on CPU’s trailing columns, initially keeping the accepted 83.75% GPU share. `CpuColumnSplit.cpp:83-88` passes panel 256 and `:66` reserves using panel 256. `CpuMatmul.cpp:157-223` uses panel size for two mapped B panels and the C block.
- Historical exactness proof: spec 58 `implementation_notes.md:909-910` covered 256/128/64/576, not 1024. Historical CPU-only throughput at a different shape: 1.5–1.6 TFLOPS at panel256 vs 2.38–2.40 at 512/1024 (`:911-919`). T21b production slice averaged ~10.7 ms over 36 calls and is close to GPU part (`:1181`). These support a test, not a model speed prediction.
- Static sizing for M=1664, K=2560, Ncpu=1664, rowBlock=M, panel=1024: `bytesFor` regions are A 17,039,360 B0+B1 20,971,520 C 6,815,744 row dequant 49,152; total 44,875,776 bytes (≈42.8 MiB), page-aligned. Under existing 96 MiB reserve before margin. Recompute on actual P0 shapes and ensure `gpuColumns` admission uses selected panel before timing.
- Row splitting is deferred: CPU API can receive offset pointers in principle, but current `Linear`/GPU path only truncates first-segment columns; GPU row-range dispatch and disjoint ownership are a separate design. No code was changed, built or run.


## P1.2/P1.4 decision (2026-11-17)

- Exactness and sabotage passed for panel1024 at both measured GDN qkv M sizes. Static scratch estimate is 44,875,776 B (~42.8 MiB) at M1664, leaving ~53.1 MiB of the current 96 MiB reserve. This is only a calculation, not a model footprint measurement.
- Five A-B kernel pairs panel256→1024 at c=8576: M1664 combined median unchanged (10.552 ms both; 2/5 faster); M1460 9.503→9.446 ms (5/5 faster; ~0.75%). It fails the ≥3% microbench gate; keep panel256 and do not integrate. CPU-only subcall time improved but is not the combined gate. Source evidence commits: exactness `ccb7b3fe969c64f896f8870c76d1cf59feb606fe`, ABAB `49e18eb13805f151955a15ad7894b19d05e5317b`.
- No P1 model run or source-engine integration was done.

## Amendment 1 (2026-11-17)
User chose the single GPU runner (gpujob.py) for all model runs; direct launch is withdrawn. Codex is done with this
spec; Claude agents take over from T0. Worktree for implementers: `~/.kaplumba/dev/wt-800-impl`, branch
`agent/prefill-800-impl` from 681fb7b, build dir `build-800`.

## T0 (copilot) / R1.1 (freebuff)  (2026-11-17, coordinator)

Worktree `~/.kaplumba/dev/wt-800-impl`, branch `agent/prefill-800-impl`, base 681fb7b. HEAD `deaa890` = 681fb7b + T0.2 only (this is the "control" for later work: 681fb7b + reviewed T0 safety patch).

### T0.1 fact table (copilot, corrected by coordinator)
- Entrypoint `main()` `runtime/main.mm:450`. Guard constructed at `runtime/main.mm:457`, before `parseNativeArguments` and `runNative` (lines 458-460). Model load path: `RuntimeResources.mm:651-658` (MetalBackend), `:899-909` (weight metadata inspection), `:935-942` (loadModel).
- Lock inserted right after the guard, before argv parsing and any model inspection.
- Model run argv: `serve-native MODEL_DIRECTORY MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [...]` (`runtime/main.mm:147-162`, `runtime/engine/NativeArguments.cpp:118-122`).
- `SPLASH_FORCE_LOAD` is not read in main.mm; only host-admission code reads it (`RuntimeResources.mm:667-671`, `MemoryGovernor.cpp:140-143`). Does not disable the guard.
- Guard: hard limit 18 GiB (`ProcessFootprintGuard.hpp:24-28`); injected `Sampler = std::function<uint64_t()>` and `Stop = std::function<void(const char*)>` (`:27-28,39-42`); sampler is `proc_pid_rusage(RUSAGE_INFO_V4)` (`:30-37`); watchdog trips on samples older than 5 s (`:129-137`).
- Existing `flock` uses are cache-directory locks only (`CacheDirectory.cpp:114,170`); no prior GPU lock in Splash.
- Rust canonical path (`crates/engine/src/gpu_lock.rs:101-107`): `KAPLUMBA_HOME` as-is if set, else `$HOME/.kaplumba`, else `std::env::temp_dir()` (TMPDIR on macOS), file `gpu.lock`. Copilot could not read this file (approval boundary); coordinator read it directly. Splash implements the same order.
- Existing usage error exits 64 (`main.mm:461-464`); no existing code uses 75.

### T0.2 implementation (commit `deaa890`)
- New `runtime/engine/GpuProcessLock.hpp`: `acquire()` opens `path` with `O_RDWR|O_CREAT|O_CLOEXEC` (0600), `flock(LOCK_EX|LOCK_NB)`; EWOULDBLOCK/EAGAIN -> `Busy` (runtime_error "GPU lock is busy: <path>"); other errors -> system_error. RAII fd close.
- `runtime/main.mm`: acquired after the guard; `Busy` -> stderr + `EX_TEMPFAIL` (75).
- Test: `dev/tests/engine/splash_lock_guard_test.cpp`. Covers lock lifecycle, simultaneous child (75), abrupt child release (child `_exit(0)`, bypasses destructors; kernel releases fd), path failure fails closed, exec-inheritance (O_CLOEXEC), nested KAPLUMBA_HOME created, guard trips for over-limit / zero / failing sampler, and stale sampler.
- Makefile targets: `build-800/engine-tests/splash-lock-guard`, `test-splash-lock-guard`.

### Exact commands (all via gpujob, Amendment 1)
```
G="python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py w800 --timeout 1800 --"
$G make -j8 BUILD=build-800 build-800/engine-tests/splash-lock-guard build-800/splash
$G build-800/engine-tests/splash-lock-guard          # -> "splash lock and guard tests passed"
$G python3 -I <scratchpad>/t03_probe.py 1            # locked: rc 75, "GPU lock is busy"
$G python3 -I <scratchpad>/t03_probe.py 0            # unlocked: rc 64 (model dir missing), lock released
```
Probe: holds flock on `$KAPLUMBA_HOME/gpu.lock`, runs `build-800/splash serve-native /nonexistent-model-dir auto auto` with that KAPLUMBA_HOME.

### Sabotage results
- Busy path (`GpuProcessLock.hpp` `flock` failure check disabled with `&& false`): test FAILS with `splash lock and guard tests failed: same-process lock acquisition unexpectedly succeeded`. Reverted, rebuilt, clean pass confirmed.
- O_CLOEXEC removed: FAIL `splash lock and guard tests failed: exec'd child retained GPU lock`. Reverted; clean pass.
- create_directories removed (copilot): FAIL `cannot open GPU lock .../new/nested/gpu.lock: No such file or directory`.
- Guard zero-sample sabotage (copilot, `ProcessFootprintGuard.hpp` edited then reverted): FAIL `guard did not trip for zero sample`. Final tree has no guard change (verified: `git status` shows only Makefile, main.mm, plus new files in deaa890).

### Review (R1.1)
- freebuff: refused a second session (Limited access, "take over" would stop spec 59's session). Not taken over. Review done by a second copilot run (role: reviewer, read-only). Output `R1-review.md` in worktree.
- Findings: MEDIUM `O_CLOEXEC` missing (child could keep the lock). LOW parent dir not created (Rust engine does `create_dir_all`). Both fixed in `deaa890`.
- Checked, no finding: nonblocking flock; path precedence; guard before lock before argv/model; Busy -> 75; open/lock errors fail closed; model-run.lock is a different file (no lock-order cycle).
- Not re-reviewed after fix (coordinator verified the fix by tests and sabotage).

### T0.3 (benchmark direct invocation)
- Drivers launch `[binary, serve-native, ...]` via `server/runtime.py:517-525` Popen; `server/server.py:1661-1672` argv; `58.../bench/run.py:30-41`, `ident.py:28-35`.
- Masking/retry of 75 (open, fix before direct benchmark use): `58.../bench/run.py:173-175` (exception reported as RUN FAILED, 75 hidden); `45.../bench/carry.py:44-46`, `46.../bench/r95.py:37-39`, `48.../bench/r95.py:37-39` sleep 60 s and retry; `52.../bench/run.py:22-29` waits on pgrep before launch.
- `bench_common/gpurunner.py:41-52` records exact child rc (75 included). Runner's stray-process check (`pgrep` for splash serve-native) runs before job start; it blocked a copilot probe whose command line contained the pattern, so probes must not put `serve-native` in the gpujob command line (put it in a script file).

### Environment facts
- freebuff: tmux session `fb` belongs to spec 59 and must not be touched; a second freebuff session prompts "Take over" (refused). copilot is the reviewer fallback.
- Copilot runs can exit 0 while leaving work incomplete (T0.2 run ended with the clean verification unfinished). Coordinator re-ran the verification itself.
