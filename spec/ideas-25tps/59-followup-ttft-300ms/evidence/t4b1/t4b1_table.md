# T4b1: row-invariant prefill GEMM

**Summary:** The retry fixed the flagged bootstrap capacity error, but Gate 1 failed: the final five layer-0 projection rows for d=382 do not match S0 in q, k, v, or z. Beta and alpha match. A one-byte sabotage was detected and restored. Per the requested order, Gates 2–4 were not run. The first attempt's bootstrap failure is retained below.

## Change and build

- The existing `SPLASH_PREFILL_ROWINVARIANT_GEMM=1` selection remains default-off and selects `GgufPrefill` for prefill plans (`runtime/ops/LinearGguf.cpp:343-351`).
- `Linear::prefillScratchSize` now sizes from the maximum flagged plan row count (`runtime/ops/Linear.cpp:186-200`); the flagged prefill arena reserves 512 rows for row tensors (`runtime/model/RuntimeArenas.cpp:21-29`). Flag-off sizing follows its previous path.
- Required `gpujob.py fb59` build succeeded.
- The failed first attempt reported an input buffer of 98,304 bytes for a 1,572,864-byte requirement (32 versus 512 rows at 1,536 bf16 values per row). The retry raised that buffer capacity by 1,474,560 bytes, to 1,572,864. Other row-scaled arena tensors also use the 512-row sizing when flagged; their individual deltas and total arena delta were not measured. With the flag off, this sizing change is zero.

## Gate 1: five-row equality and sabotage

The flagged S0 and d=382 runs completed. Compared layer-0 GDN projection slices for rows 797–801 (the final 5 rows):

| Slice | S0 MD5 | d=382 MD5 | Equal |
|---|---|---|---|
| q | `a0b3bb6c88fb5a41b085bf22cb06de20` | `4453b09c60f34ae5db9d18bd9857fec1` | No |
| k | `ece09ead45eba69dd7b3e2796e152af3` | `75ab03f0c03674df39395abfd2617006` | No |
| v | `28596023d9ebbcfb64515deb77ce8578` | `cab070423cb18a2bcfb668ac999e8e3f` | No |
| z | `d8b8b465c66e9318072a282929ad2c8c` | `6600306a6a0ef06a99ece74ba3459b8e` | No |
| beta | `e3d336705109e7f5176cd5d70e3ebf2f` | `e3d336705109e7f5176cd5d70e3ebf2f` | Yes |
| alpha | `3d3ad0b1b428c0551996270605487974` | `3d3ad0b1b428c0551996270605487974` | Yes |

Sabotage flipped byte 0 of `layer-0-gdn_k_projectionrow-797.bin`: its MD5 changed from `21fe8122344284af1459b0d4a9557868` to `c40471c91302b20ed85d2d76571a50e9`; the byte comparison detected it and the original MD5 was restored. The clean dump comparison still fails because the q/k/v/z differences above are real. Evidence: `gate1_md5.txt`, `gate1_sabotage.txt`, `gate1_projection_manifest.jsonl`, and `gate1_comparison.json`.

## Gates 2–4

Not run because Gate 1 failed, as instructed. Answer identity, flag-off identity, ABAB timings, and physical-memory measurements remain unknown. Raw dump binaries were deleted after comparison; manifests and md5 evidence remain.

## First attempt record

The first attempt failed during flagged runtime bootstrap with `maximum_prefill threw: projection input buffer holds 98304 bytes, needs 1572864`. The retry harness reused and replaced that run directory, so the original server log is no longer present. No gates ran in the first attempt.
