# T3b3: sampled target/DFlash distribution

Date: 2026-10-31. Splash source commit: `3a037c7` (`test(splash): T3b3 sampled distribution`). No model weights were loaded; this test calls the production Metal sampling and DFlash acceptance kernels with synthetic inputs.

## Fixture

- Target probability over non-stop token IDs 10–13: `p=(1/8,1/8,1/4,1/2)`; all other logits are `-inf`.
- DFlash candidate IDs 10 and 11 have `q=(3/4,1/4)`. Both values are exact binary fractions; the nonuniform pair exercises candidate-to-q lookup.
- Two fixed-context scenarios, 16,384 samples per arm each: output row 0 with randomized accept/reject; output row 1 after forcing row 0 accepted with `u=0`. Identical logits on all verify rows make the target row-1 reference distribution p.
- Target uses production `Sampling::addInitial`; DFlash uses `Sampling::addVerify` and `Sampling::addAcceptance`. Proposal IDs are generated on the host at q, while acceptance and correction use independent fixed-seed uniforms mapped to `[0,1)`.
- Pearson goodness-of-fit against p and two-sample homogeneity use 3 degrees of freedom and threshold 16.27 (`alpha=.001` per comparison). Every trial asserts that its requested output row was retained.

## Clean result

Command (from `/private/tmp/splash-50tps-control`):

```sh
make build/engine-tests/target-sampling -j4
make build/splash.metallib
/usr/bin/time -p env MTL_SHADER_VALIDATION=1 build/engine-tests/target-sampling build/splash.metallib
```

The clean run passed in 33.76 seconds. Test binary SHA-256: `51c1528ed6760bbf12b535df02cf64389ae135f07f0ed8b393c2df85c42a1e98`. Restored production metallib SHA-256: `b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`.

```text
position 0 N=16384 target=[1978,2068,4086,8252] DFlash=[2082,2132,4071,8099]
  chi2(target,p)=3.05176 chi2(DFlash,p)=5.21814 chi2(parity)=5.09852
position 1 N=16384 target=[2049,2016,4134,8185] DFlash=[2024,1971,4120,8269]
  chi2(target,p)=0.859009 chi2(DFlash,p)=4.04065 chi2(parity)=1.11393
target_sampling_metal_test: PASS
```

All six statistics were below 16.27.

## Fail-first checks

Each temporary shader sabotage was compiled into `build/splash.metallib`, run with the same test binary, observed to fail at `sampled DFlash Monte Carlo distribution`, then reverted before the next sabotage. The clean metallib was rebuilt and the full test rerun successfully.

| Sabotage | DFlash chi-square at row 0 | Failure |
|---|---:|---|
| Return `probabilities[0]` for every matching candidate in `sparse_lookup` | 1020.785760 | DFlash goodness-of-fit failed |
| Change acceptance from `u*q < p` to `u*q < 2*p` | 5620.975377 | DFlash goodness-of-fit failed |
| Omit `q * kept_mass` subtraction in the rejection residual | 3240.378932 | DFlash goodness-of-fit failed |

These checks show the fixture detects candidate-probability indexing, acceptance-ratio and residual-correction faults in the exercised kernels. The fixture uses synthetic fixed p/q and host-generated proposal IDs; it does not validate Runtime probability wiring, DFlash proposal generation, model-forward parity, PRNG integration, KV rollback or real-model sampled output distribution.
