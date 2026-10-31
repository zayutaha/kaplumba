# T3b2: sampled verifier Metal regression

## Scope and result

Added `nonOneHotAcceptanceAndResidual` to Splash's `dev/tests/engine/target_sampling_metal_test.mm`. It invokes the production `Sampling::addVerify` and `Sampling::addAcceptance` operators and the production `decode_sample_vocabulary_draw` and `decode_accept_dflash` Metal kernels. It does not load model weights and does not prove end-to-end PRNG or live model distribution exactness.

The first fixture gives every row a non-one-hot proposal distribution `q=(0.4,0.6)` over candidate tokens 0 and 1, and target probabilities `p=(0.1,0.2,0.3,0.4)`. The draft proposes token 0 at row 0 and token 1 at row 1. With acceptance uniforms 0.2 and 0.5, row 0 accepts and row 1 rejects. Correction draws at uniforms 0, 0.4, and 0.45 must yield token IDs 2, 2, and 3. These values exercise zero-mass prefix handling, residual-mass scaling, and subtraction of every candidate's q mass from that row's target p. The test's setup explicitly assigns the same two-candidate q distribution independently to each row; it does not infer q at one position from another.

A second exact binary fixture uses `p=(0.25,0.25,0.25,0.25)`, `q=(0.5,0.5)`, and acceptance uniform 0.5. It pins the current production contract `u*q < p`: equality rejects and corrects to token 2. Uniform 0.4999 is just below the boundary and accepts token 0. The current strict comparator is preserved. `UINT32_MAX` candidate sentinels have zero q; production `kept_weight` checks `token >= row.vocabulary` before indexing logits (`runtime/metal/kernels/decode/sampling.metal:654-658`).

## Build and checks

Isolated Splash tree: `/private/tmp/splash-50tps-control`, control baseline `cc3237738279b883bac2e908c409fdf74702c1d5` plus the copied pre-existing user patch, with test change committed as `ba3bd14`. Test-only source commit `ba3bd14` changes no production runtime behavior. Test binary SHA-256: `10c89d1def0d241debe0177f03502982820f620e86422729a0fb45dd1844e0c5`; metallib SHA-256: `b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`.

```sh
make build/engine-tests/target-sampling -j4
MTL_SHADER_VALIDATION=1 build/engine-tests/target-sampling build/splash.metallib
```

The clean command completed with `target_sampling_metal_test: PASS` after both sabotages were reverted.

## Fail-first sabotage

Each sabotage was built into the production metallib, then the focused test binary was run with Metal shader validation enabled:

1. At `runtime/metal/kernels/decode/sampling.metal:764-767`, replaced `max(draft_weight - proposal_probability * kept_mass, 0)` with `draft_weight`. The named new stage failed with `non-one-hot residual produced the wrong correction token`.
2. At `runtime/metal/kernels/decode/sampling.metal:1503`, changed `uniform * q < p` to `uniform * q < 2 * p`. The named new stage failed with `non-one-hot proposals did not accept row 0 and reject row 1`.

Both source mutations were restored and the metallib rebuilt before the passing run. During initial test development, the residual sabotage was first caught by an older test before reaching the new case; the new case was moved ahead of the existing speculative tests, and the final sabotage run failed specifically in its own named stage.

## Limits and next gate

This deterministic test verifies the verifier math for explicit p, q, and uniform inputs. It does not prove that the runtime supplies correct per-position p/q tensors, advances KV state correctly after rejection, or uses an unbiased PRNG. T3b1 must add a true target-only native decode reference; T3b3 must compare end-to-end sampled output distributions using a preregistered procedure.
