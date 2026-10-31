# T3b1a — target-only greedy control and warmup

Date: 2026-10-31  
Splash source commit: `508c01f` on `/private/tmp/splash-t3b1-worktree`  
Target: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`, resolved model identity ending `aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511`.

## Change

Added `SPLASH_DECODE_MODE=target-only-greedy` / `--decode-mode target-only-greedy` as a diagnostic mode that reaches the native child and `Runtime`. It reuses the target and the fixed eight-row verify tile, bypasses DFlash proposal generation and commit, selects target row 0, and commits exactly one target row. The mode refuses sampled and constrained requests. The helper initializes a single active verify row; the target tile remains physically eight rows, so this is a semantic control and not a one-row throughput result.

`warmupDecodeBatch` now checks emitted and committed rows against the before-state lengths. Target-only warmup requires one target KV/state advancement and unchanged draft context; DFlash warmup still requires a complete draft window. The warmup detail names the active mode. Runtime-oracle coverage also checks short greedy parity, no DFlash graph growth, no proposal/selection dispatch in the target-only decode, a one-token prompt budget, state-lane release/rebegin, and reset back to DFlash.

## Verification

Focused build command:

```sh
make BUILD=/private/tmp/splash-t3b1-build \
  /private/tmp/splash-t3b1-build/engine-tests/native-arguments \
  /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle
```

Argument parser test:

```sh
/private/tmp/splash-t3b1-build/engine-tests/native-arguments \
  dev/tests/engine/native_command_golden.txt dev/tests/fixtures/model-configs
```

Output: `native arguments tests passed`. Cases cover default DFlash, explicit target-only and DFlash overrides, inherited mode, and invalid CLI/environment values.

Warmup oracle command:

```sh
/private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  /private/tmp/kaplumba-splash-ggufs/iq2 \
  --expert-memory 3G --ple-memory 32M --max-context 8192 --warmup-eos-only
```

Output:

```text
ple_memory=streamed
ane_ffn_outcome=unsupported the target's FFN layers are not all dense
ane_ffn_context=262144 no_ane_context=262144 checks_context=124608
ane_ffn_share=0 ane_ffn_minimum_rows=0
warmup_eos=PASS prefill_stop=49276 decode_stop=198
```

The oracle includes `ProcessFootprintGuard`. With `--ple-memory 17M`, model loading refused before the oracle could load the table: `the row cache holds no row of per_layer_token_embd.weight`. Raising only that test budget to `32M` passed.

Fail-first check: changed the target-only warmup advancement expectation from `+1` to `+2`, rebuilt, and started the guarded target-only live server. Startup failed with `decode warmup B1 mismatch [results=1, lane=0, reason=target-only warmup did not commit one target row]`. Restored `+1`, rebuilt, and reran the clean startup. This exercised the production warmup assertion; it was not a failure injected into the focused oracle binary itself.

## Limits and outcome

The native runtime-oracle and focused argument test passed, and the target-only server successfully completed a 256-token greedy request. Fixed1 and target-only token IDs matched over those 256 tokens. Target-only measured about `17.2 tok/s` in a traced screen. This is a diagnostic baseline, not a speed acceptance result. Sampled mode is intentionally rejected by the comparator, and no claim about sampled exactness or 50 tok/s follows from this task.

The source commit contains only the target-only control and focused tests. Unrelated dirty Splash changes—including fixed-row controls, selector tracing, and expert-predictor/cache work—remain unstaged in the isolated worktree.
