# T2.4a.5a handover — layout-correct V fingerprints

- Splash worktree: `/private/tmp/splash-s2-v-witness`
- Branch: `luna/s2-v-witness`
- Base: `87bd91531f118199931edb3554496152350905f3`
- Commit: `192cedc60acfbb72ecdcd7fdff71afcb35987959`
- Changed path: only `dev/tests/engine/model_runtime_oracle_test.mm`
- No model was loaded and no GPU benchmark/test was run. The build compiled/linked its normal Metal artifacts; the test ran only its CPU `--row-oracle-contracts-only` contracts.

## Implementation

Factored the per-layer/token fingerprinting into `kvLayerTokenFingerprint`, which is called by both production oracle capture and CPU synthetic contracts. V indexing now follows `kv::Layout::valuesTokenMajor`: token-major V uses `splash_kv_key_element`; dimension-major V uses `splash_kv_value_element`. Key indexing and scale indexing are unchanged, as is combined hash byte ordering.

Synthetic tests invoke this same helper directly with storage patterns for all four combinations of BF16/INT8 and token-major/dimension-major. They mutate a selected token's V bytes and require its V/combined hashes to change; mutation of a later unused suffix token must leave the selected token hashes unchanged. INT8 also checks selected-value-scale sensitivity and unused suffix scale invariance.

## Build and tests

Build:

```sh
make BUILD=/private/tmp/splash-s2-v-witness-build \
  CARGO_TARGET_DIR=/private/tmp/splash-s2-v-witness-cargo \
  /private/tmp/splash-s2-v-witness-build/engine-tests/model-runtime-oracle
```

CPU-only contracts:

```sh
/private/tmp/splash-s2-v-witness-build/engine-tests/model-runtime-oracle \
  unused unused --row-oracle-contracts-only
```

Final result:

```text
row_oracle_prestate_contracts=PASS
row_oracle_prefill_kv_contracts=PASS
row_oracle_kv_layout_contracts=PASS
```

`git diff --check` passed.

Fail-first: changed the live helper to always use the dimension-major V offset, rebuilt, and reran CPU contracts. It failed with:

```text
model_runtime_oracle_test: FAIL: KV layout fingerprint ignored mutation of the selected value token
```

Restored the layout branch, rebuilt and reran; all three contract groups passed. During initial test authoring the synthetic span array was incorrectly ordered and the CPU run segfaulted; the array is now populated by physical tensor index, and the passing test/fail-first above are after that correction.

## Limits and next gate

This is source/CPU evidence that the helper selects the correct layout address and excludes unrelated suffix-token V bytes for synthetic layouts. It is not evidence of target prefill equality or full runtime page correctness. Coordinator should rebuild/run the serialized INT8 / FP32-state `--row-aligned-only` oracle on the IQ3_S target using this commit. Interpret the new per-position V report only after verifying runtime lane-table agreement and fail-closed pre-state gates. The earlier 288→0 counts from the misindexed witness remain invalid as a per-position V equality claim.

## Cleanup

After coordinator picks/merges the commit:

```sh
git worktree remove /private/tmp/splash-s2-v-witness --force
```
