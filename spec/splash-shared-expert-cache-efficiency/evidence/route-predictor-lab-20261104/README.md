# Offline route predictor lab (2026-11-04)

Scope: CPU-only offline experiment. No target model was loaded. The predictor uses target token ID, block ID, and the immediately preceding block's top-10 route IDs. It does not receive the target router's hidden-state input. These results measure a reduced-feature route-label predictor, not production router fidelity or live MTP benefit.

## Dataset and split integrity

Source: `/private/tmp/mtp-route-dataset-v2-rebuild`; corpus SHA-256 is `b20e64ba06c51f1367fb3e0e4bb36651a2324f3496c5deb1752df3e10dbf6eda`. Exact JSONL and summary hashes are in `source-hashes.sha256`. The streaming exporter wrote `training.bin`, `validation.bin`, and `test.bin`; their row counts are 92,736 / 86,640 / 327,984. It found 90 sessions/groups, exactly 30 groups in each split, with no group overlap. It checked split tags, duplicate sample IDs, session/group consistency, token/block/label ranges, label uniqueness, and previous-route blocks/IDs. The source builder summary states feature causality as current target input token plus only earlier target-block routes for the same request/cycle/lane/position. Binary hashes are in `artifact-hashes.sha256`.

Exporter command:

```sh
ruby export_official_splits.rb TRAINING-examples.jsonl VALIDATION-examples.jsonl TEST-examples.jsonl v2rebuild
```

Observed export runtime was 21.64 s; peak process footprint was 157,581,864 bytes. The first exporter attempt revealed the system Ruby lacks `Array#tally`; it was replaced with `each_with_object`, after which all three splits exported and group checks passed. An initial reader check also caught the exporter writing vocabulary=1; exporter was fixed to patch the global max-token vocabulary into all headers, and the final reader checks passed.

## Offline predictor results

All commands ran in `/private/tmp/route_lab_hardened` with `c++ -std=c++17 -O3 -Wall -Wextra -Werror`. Seed is 1. Train/validation/test scores below are the first official evaluation run; test was not used for checkpoint selection.

| Model | Validation recall | Test recall | Test exact-set accuracy |
|---|---:|---:|---:|
| Token/block frequency lookup | 0.282662 | 0.210467 | 0.004006 |
| Low-rank rank 16 | 0.381716 | 0.302317 | 0.002110 |
| Small MLP | 0.369627 | 0.285364 | 0.003098 |

The frequency figures exactly match the source builder's validation/test baselines. Per-proposal-status test recall (`anchor / accepted / rejected / verified_unused`): frequency `0.213230 / 0.209789 / 0.200576 / 0.222404`; low-rank `0.304739 / 0.301139 / 0.296752 / 0.309791`; MLP `0.286459 / 0.287176 / 0.274438 / 0.292446`. Full JSON metrics and training logs are adjacent.

Original score runs:

```sh
./route_model_lab v2rebuild/training.bin v2rebuild/validation.bin v2rebuild/test.bin frequency
./route_model_lab v2rebuild/training.bin v2rebuild/validation.bin v2rebuild/test.bin lowrank 20 16 0.003
./route_model_lab v2rebuild/training.bin v2rebuild/validation.bin v2rebuild/test.bin mlp 20 16 0.003
```

Frequency took 0.30 s; low-rank took 7.87 s and selected epoch 2 after validation recall peaked at 0.381716; MLP took 45.05 s and selected epoch 9 after validation recall peaked at 0.369627 (15 epochs completed with early stopping). These runtimes are CPU lab timings, not serving latency.

## Low-rank checkpoint round trip and latency

Checkpoint format is opt-in and local to this lab (`LRK1`, version 1). It stores model dimensions and float32 parameters in explicit little-endian fields, with an FNV-1a 64-bit accidental-corruption checksum over the parameter payload. Writes go to `FILE.tmp`, flush, then rename. Load rejects bad magic/version, dimension/count/length mismatch, checksum corruption, and non-finite parameters. This is an offline format, not a production artifact format; FNV-1a is not cryptographic authentication.

Reproducibly train/choose on training and validation only, save selected checkpoint, and round-trip every validation prediction bit-for-bit:

```sh
./route_model_lab v2rebuild/training.bin v2rebuild/validation.bin - lowrank 20 16 0.003 --save-checkpoint lowrank-r16-seed1.lrkc
```

The `-` test argument skips test loading/scoring. The selected validation recall was again 0.381716 at epoch 2. Training plus validation round-trip took 8.19 s; peak footprint was 246,448,680 bytes. Checkpoint size is 16,797,688 bytes. Seven negative integrity/compatibility checks pass with:

```sh
python3 checkpoint_integrity.py
```

The validation workload was warmed on 1,000 rows, then scored five times per process. Five process runs yielded 2,021.13–2,034.90 ns per token/block prediction, median 2,032.61 ns; each run scored 433,200 predictions. The command is:

```sh
./route_model_lab --bench-checkpoint lowrank-r16-seed1.lrkc v2rebuild/validation.bin 5
```

The measured path includes feature embedding, prior-route reduction, 512 expert scores, and top-10 selection; it excludes the target model and production integration overhead. The benchmark process peak footprint was 56,443,288 bytes including the loaded validation data and checkpoint. The current lab has no production feature interface or runtime caller; deploying would require new target-router integration and a compatibility/version gate. This work does not add either.

No per-conversation model metrics were retained in the binary protocol, and no additional test-set scoring was done for checkpoint work. Existing next-block cache admission predictors are not comparable score predictors: no existing target-router top-10 score model was found in the inspected evidence.
