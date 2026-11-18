# T9 engine-side build and identity

## Build

- Source: `agent/load-62` HEAD `8d0524ce43cddd98f1cd0ffc730a451968e934f0` (the requested `8d0524c`). Tracked worktree clean; pre-existing untracked files are recorded in [git-status.txt](evidence/t9/git-status.txt).
- Clean command, through `gpujob`: `make clean BUILD=build-62`.
- Release command, through `gpujob`: `make -j8 BUILD=build-62 build-62/splash build-62/splash.metallib build-62/host-step.metallib`.
- Makefile recipe: `BUILD := build`, `TARGET := $(BUILD)/splash`, `LIB := $(BUILD)/splash.metallib`, `HOST_STEP_LIB := $(BUILD)/host-step.metallib`. The production target links `$(TARGET)` from the engine main object and production library. C++ and Objective-C++ use `-O3 -Wall -Wextra -Werror` (Objective-C++ also `-fobjc-arc`); production Metal uses `-std=metal4.0 -O3 -Wall -Wextra -Werror`. No debug `-g` flag is present. The binary is arm64 Mach-O and records minimum macOS 26.4. This confirms the optimized production/release recipe.
- Build log: [build.log](evidence/t9/build.log); runner log: [build-gpujob.log](evidence/t9/build-gpujob.log). Clean runner log: [clean-gpujob.log](evidence/t9/clean-gpujob.log).

SHA-256:

| Artifact | SHA-256 |
|---|---|
| `build-62/splash` | `cfb422bf1d2829956ed6259b40c87eed65ec1668bd05d9212be6fd9f05d269c6` |
| `build-62/splash.metallib` | `6f842b8c8adb37166fb79c43cfd66f3327474e0b0e928f266c58747b7ba49181` |
| `build-62/host-step.metallib` | `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb` |

Hash file: [build-sha256.txt](evidence/t9/build-sha256.txt). Hash/build evidence is in the build logs above.

## Flag reach

Trace run used `SPLASH_WARMUP_ALLOC_ONLY=1 SPLASH_SKIP_COMPOSITE_WARMUP=1 SPLASH_LOAD_TRACE=1` as `ident.py` K=V arguments. Engine log confirms both paths:

```text
SPLASH_LOAD_TRACE phase=warmup_maximum_prefill ts_ms=3773.381 ms=308.483
SPLASH_LOAD_TRACE phase=warmup_composite_state_restore_skipped ts_ms=5414.008 ms=0.000
```

The warmup allocation-only path ran (~308 ms) and composite state-restore warmup was skipped. Trace log: [server.log](evidence/t9/trace-flags/server.log); `gpujob` log: [trace-flags-gpujob.log](evidence/t9/trace-flags-gpujob.log). The short trace prompt also matched its reference hash in [trace-flags.json](evidence/t9/trace-flags.json).

## Identity (both flags ON)

Ran `ident.py` through `gpujob` twice with scenarios `short,chat4,mid,paste5k,paste8k,followup`, both flags set as K=V arguments, against the specified build binary.

| Prompt | deaa890 ref | on-1 | on-2 | Result |
|---|---|---|---|---|
| short | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | PASS |
| chat4 | `c351f25aec70024bfccf3b8a4b4fe762` | `c351f25aec70024bfccf3b8a4b4fe762` | `c351f25aec70024bfccf3b8a4b4fe762` | PASS |
| mid | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | PASS |
| paste5k | `47452f3071195907d4b76af5ab70ec7e` | `47452f3071195907d4b76af5ab70ec7e` | `47452f3071195907d4b76af5ab70ec7e` | PASS |
| paste8k | `8b3c0854a2df352fc430ac78fe9479fb` | `8b3c0854a2df352fc430ac78fe9479fb` | `8b3c0854a2df352fc430ac78fe9479fb` | PASS |
| followup | `a81769ce2c0b1d2788c0544f9f969510` | `a81769ce2c0b1d2788c0544f9f969510` | `a81769ce2c0b1d2788c0544f9f969510` | PASS |

`chat4` and `followup` hashes are over their per-turn lists, using `ident.py`'s JSON hashing. Raw outputs: [on-1.json](evidence/t9/on-1.json), [on-2.json](evidence/t9/on-2.json); per-run MD5 files: [on-1-md5.txt](evidence/t9/on-1-md5.txt), [on-2-md5.txt](evidence/t9/on-2-md5.txt). Engine logs: [on-1/server.log](evidence/t9/on-1/server.log), [on-2/server.log](evidence/t9/on-2/server.log). Runner logs: [on-1-gpujob.log](evidence/t9/on-1-gpujob.log), [on-2-gpujob.log](evidence/t9/on-2-gpujob.log).

## Verdict

**PASS — engine side.** Clean optimized release build succeeded, both flags were verified in the engine trace, and both six-prompt identity runs match every reference. No install or `~/.kaplumba/bin` changes were made; stopping at the requested engine-side report.

## Install (coordinator, 2026-11-18)

- Backup: `~/.kaplumba/bin/stack.bak-20261118/` (full copy of `bin/stack` before install, `cp -Rp`).
- Installed via atomic rename into `~/.kaplumba/bin/stack/`: `splash`, `splash.metallib`, `host-step.metallib`.
- Installed SHA-256 matches the T9 build (cfb422bf..., 6f842b8c..., 9f94af73...).
- Backup SHA-256: `splash` a0df4824c4257977b6582a3d0d530fae55b9e6ce99dc9c4848779cf5a4ccc184 (changed);
  `splash.metallib` and `host-step.metallib` identical to the new build (unchanged content).
- Rollback: `cp -p ~/.kaplumba/bin/stack.bak-20261118/splash ~/.kaplumba/bin/stack/splash` (the two metallibs were already identical; restore them too if needed).
- splash-chat ENGINE_ENV and readiness poll are NOT changed here (agy side, pending end-to-end check).
