# V2 route dataset build

## Result

The authoritative dataset was built from all 24 validated v2 capture batches (144 serialized requests) on 2026-11-04. The dataset tool reports 507,360 examples and 3,543 paired decode cycles, with complete 48-block MoE route coverage in every paired cycle. The persisted [summary](mtp-route-dataset-v2-summary.json) includes per-batch SHA-256 values for decode traces, MoE traces, capture maps, and conversation contexts.

| Split | Examples |
|---|---:|
| Training | 92,736 |
| Validation | 86,640 |
| Test | 327,984 |

## Baseline definition

The offline baseline counts observed expert labels in the training split, separately for each target block and `(block, target input token)`. For each validation/test example, it predicts the ten most frequent experts for that block and token; when the token has no training observations for that block, it falls back to the block-wide training frequencies. Ties are resolved by expert ID. Recall is total predicted/observed expert-label intersection divided by total observed labels across the split. Proposal status is reported as a subgroup only; it is not an input feature. This is a frequency baseline, not a trained predictor or a runtime cache-hit estimate.

| Split | Overall recall | Token-specific training coverage |
|---|---:|---:|
| Validation | 0.2826615882 | 0.5905817175 |
| Test | 0.2104669740 | 0.5157324748 |

Token-specific coverage is the sample-weighted aggregate of the proposal-status subgroups in the summary.

## Capture and memory guard

Each batch used one server/model process at a time with `SPLASH_FORCE_LOAD=1`, `SPLASH_EXPERT_CACHE_POLICY=lru`, `--max-context 8192`, and `--expert-memory 5400M`. Decode, MoE, and expert-slot traces each had a 2 GiB cap. The expert-slot cap is reflected in the required intact `end` footers; every batch validator reported no decode/MoE drops, no trace truncation, and complete context/request identity checks. A physical-footprint sampler recorded every 0.5 seconds.

Across 6,822 footprint samples from the 24 completed batches, per-process physical footprint ranged from 13,672,698,152 to 16,162,574,896 bytes (about 12.73–15.05 GiB); end-of-batch samples ranged from 13,702,844,712 to 13,710,561,696 bytes (about 12.76 GiB). The recorded maxima remained below the engine's 18 GiB live guard. `phys_footprint` is the measurement here, not `ru_maxrss`.

## Input and output identity

- Corpus SHA-256: `b20e64ba06c51f1367fb3e0e4bb36651a2324f3496c5deb1752df3e10dbf6eda`.
- Corpus manifest SHA-256: `91e8d2f0643f633dc0996e2b092f38cc24a89a775ea064153eae6a5eed85d591`.
- Request-view SHA-256: `db2bbbf4f261c453d59c488b1fdf9971f221ddd7ba46e9cbebb5adeb862e97d3`.
- Summary SHA-256: `99a5b0a6dfa5eb2505c3d0d3fadf38b4d4432498b053446d505a6af3cf9ba92e`.
- Built dataset: `/private/tmp/mtp-route-dataset-v2-final`.

Reproduction command: `/private/tmp/build_v2_dataset_all.sh`. The script now builds into the versioned `mtp-route-dataset-v2-final` path and refuses to proceed if that output already exists. It does not remove prior output. The map parser change is committed in the bridge checkout as `f0d7c42a096c393e20b9f6d3fc0db14dec551cce`; it accepts a one-row JSONL receipt in addition to multi-row JSONL, a JSON array, or a `{ "requests": [...] }` wrapper. A fail-first regression test reproduced the original one-row parser error; the test and all parser tests pass after the fix (13 tests, 52 assertions).
