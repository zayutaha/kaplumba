# T7.3a native logical verify-row controls

Worktree `/private/tmp/splash-s2-row-controls`, based on `87bd91531f118199931edb3554496152350905f3`. Build outputs were isolated in `/private/tmp/splash-s2-row-controls-build`; `CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo` was set for all make calls. No model/server/GPU process was run.

## Change

- Native `--verify-rows` and inherited development `SPLASH_VERIFY_ROWS` accept `auto|all|fixed1|fixed2|fixed3`. Default stays `auto`. A valid CLI option takes precedence over a valid environment value. An invalid environment value errors before CLI parsing (including when a CLI option is present), matching the requirement that invalid env values fail clearly.
- Existing Runtime fixed1/2/3 `selectorMaximumRows` caps remain unchanged. Sampler and graph remain unchanged.
- Runtime telemetry now reports configured cap, whether an adaptive VerifyBudget actually exists, and the compile-time `SPLASH_TARGET_VERIFY_ROWS` width (8). Status JSON preserves `verify_rows:auto|all` where configured and adds `verify_rows_adaptive` and `physical_target_verify_rows`; it no longer infers config from budget presence.
- Native usage banner lists the added choices. Exact engine status golden updated at `dev/tests/engine/status_golden.json`.
- Parent screen caveat: fixed1/2/3 are logical selector caps and the physical target graph remains 8 rows. They do not reduce physical graph width. Root reported an actual `all` candidate at 7000M exhausting 64 slots/block after 2 output tokens (up to 80 needed per layer for 8 rows); 5500M rejected below a 6992M minimum. This task does not address that capacity issue.

## Verification

Focused CPU tests passed:

```sh
CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo make BUILD=/private/tmp/splash-s2-row-controls-build /private/tmp/splash-s2-row-controls-build/engine-tests/native-arguments /private/tmp/splash-s2-row-controls-build/engine-tests/runtime-status
/private/tmp/splash-s2-row-controls-build/engine-tests/native-arguments dev/tests/engine/native_command_golden.txt dev/tests/fixtures/model-configs
/private/tmp/splash-s2-row-controls-build/engine-tests/runtime-status dev/tests/engine/status_golden.json
git diff --check
```

Sabotage checks, restored afterward:

- Changed parser's live `fixed2` mapping to `Fixed3`; native argument test failed diagnostically: `--verify-rows fixed2 was not parsed`.
- Changed status's live configured-cap reporting to hardcoded `auto`; status test failed diagnostically: `fixed logical cap was confused with adaptive-budget availability or graph width`.
- Both source mappings were restored and focused tests passed afterward.

Full binary target was attempted:

```sh
CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo make BUILD=/private/tmp/splash-s2-row-controls-build /private/tmp/splash-s2-row-controls-build/splash
```

It stopped before Metal compilation because `xcrun metal` reported `cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain`. I did not install components. The changed `runtime/main.mm` object compiled successfully with:

```sh
CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo make BUILD=/private/tmp/splash-s2-row-controls-build /private/tmp/splash-s2-row-controls-build/engine/main.o
```


## Follow-up: Metal Toolchain restored and full build passed

The initial full-build limitation was environmental and has been resolved without changing source. Before installation, `xcrun -f metal` pointed at Xcode's stub and no `xcodebuild -downloadComponent` process or installed Metal component was present. Ran the authorized command:

```sh
xcodebuild -downloadComponent MetalToolchain
```

It downloaded the 838.9 MB asset successfully (`Metal Toolchain 27B47`, asset path reported under `/System/Library/AssetsV2/com_apple_MobileAsset_MetalToolchain/...`). Afterwards `xcrun -f metal` resolved to `.../MetalToolchain-v27.2.47.0.../usr/bin/metal`; `xcrun metal --version` reported `Apple metal version 32023.922 (metalfe-32023.922.4)`, target `air64-apple-darwin27.0.0`.

Full Splash build and focused tests then passed, still with no model/GPU execution:

```sh
CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo make BUILD=/private/tmp/splash-s2-row-controls-build /private/tmp/splash-s2-row-controls-build/splash
CARGO_TARGET_DIR=/private/tmp/splash-s2-row-controls-cargo make BUILD=/private/tmp/splash-s2-row-controls-build /private/tmp/splash-s2-row-controls-build/engine-tests/native-arguments /private/tmp/splash-s2-row-controls-build/engine-tests/runtime-status
/private/tmp/splash-s2-row-controls-build/engine-tests/native-arguments dev/tests/engine/native_command_golden.txt dev/tests/fixtures/model-configs
/private/tmp/splash-s2-row-controls-build/engine-tests/runtime-status dev/tests/engine/status_golden.json
```

Both focused tests printed `passed`. The built binary's usage output includes `--verify-rows auto|all|fixed1|fixed2|fixed3` (invoking `splash --help` prints the existing expected-command error plus usage). Source checkout remains clean at commit `36b26f74c9b466f11f85c7babc2a5366cace1315`.

Source-free build artifact hashes:

- `splash`: `b10e56b8e31ae2d919e7180ff364739c8f21eca6df8f82c45f0cfbab6c16fb73`
- `splash.metallib`: `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`
