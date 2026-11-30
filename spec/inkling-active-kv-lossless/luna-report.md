# Luna report: active Inkling KV lossless compression

## Decision

**No runtime change.** A runnable BF16 codec prototype is included, but no model-backed active KV capture, compressed attention kernel, or matched running-chat measurement was available in this isolated Splash checkout. The offline fixture saves 4.30% of the 6 MiB page-shaped BF16 payload. Its Python decoder is not an attention implementation and is too slow to support a performance claim. Production acceptance therefore fails: active KV bytes, process physical footprint, attention exactness, greedy tokens, and decode/first-token timing were not measured for a candidate.

```text
raw BF16 page: 6,291,456 B
fixture codec: 6,021,184 B  (-4.30% encoded bytes)
active allocation / OS footprint / answer quality: not measured
```

The 290/585 MiB 32k/64k figures remain the hypotheses in the request. Applying the fixture's 4.30% rate to those would only be a projection and is not evidence that model KV compresses at that rate. In addition, the current allocator uses fixed-size pages and aligned extents; the byte count above does not prove that a smaller backing allocation or physical footprint would result.

## Prototype and commands

- [codec.py](codec.py): versioned independent block format, K/V-separated calls, 1,024 BF16 words per block, a per-block exponent base and packed exponent deltas, exact sign/mantissa bits, literal escapes for exponent 0/255 values (including signed zeros, subnormals, infinities, and NaN payloads), CRC32, offset directory, 16-byte block alignment, and raw fallback.
- [test_codec.py](test_codec.py): exact random-bit round trips, edge sizes, special bit patterns including special literals inside a coded block, coded and raw blocks, block-at-a-time reads, malformed identity/directory, and checksum sabotage.
- [bench_codec.py](bench_codec.py): deterministic, generated public-test-text-seeded BF16 fixtures in the production Inkling geometry. It does not load a model, use a GPU, or read any conversation.
- [evidence/codec_benchmark.json](evidence/codec_benchmark.json): raw output from the page-shaped measurement.

Run from this directory:

```bash
python3 -m unittest -v test_codec.py
python3 bench_codec.py
```

The recorded run took 1.20–1.22 seconds to encode each 3 MiB tensor and 1.70 seconds to decode it in Python. Single 2 KiB block decoding took 9.0–9.4 ms with Python allocation tracking enabled and peaked at 56–57 KiB of Python allocations. These are actual CPU prototype timings from one run, not Metal timings and not a paired benchmark. The reported scratch estimate is a format-level estimate; Python's measured allocation peak is separately shown in the raw JSON. Full `decode()` materializes a whole tensor and must not be used as the proposed attention path. `decode_block()` provides independently addressed blocks with bounded block-sized output, but no production attention arithmetic calls it.

## Evidence and limits

| Item | Observation | Status |
|---|---:|---|
| Production geometry from `runtime/ops/PagedKv.hpp` and Inkling layout | Page32, 48 attention layers, 8 KV heads, dimension 128, BF16; K and V together are 6,291,456 B per full model page | Source-confirmed |
| Codec fixture, K | 3,145,728 B raw; 3,010,592 B encoded; 4.296% lower | Measured synthetic data |
| Codec fixture, V | 3,145,728 B raw; 3,010,592 B encoded; 4.296% lower | Measured synthetic data |
| Headers, directory, and alignment | Included in encoded sizes; 1,536 coded blocks per tensor, no raw blocks in this fixture | Measured synthetic data |
| Special-value and random-word restore | Bitwise BF16 identity in unit tests | Tested |
| Corruption rejection | A deliberately changed checksum raises `block 0: checksum mismatch` | Tested; sabotage confirmed below |
| Active 8k/32k/near-64k run | No candidate run | Not measured |
| Peak physical footprint and active KV allocation | No candidate run | Not measured |
| Ordinary attention and decode entry exactness/timing | No compressed backing integration or Metal decoder | Not measured |
| Greedy output IDs/logits | No runtime candidate | Not measured |

The spec's idle snapshots under `spec/inkling-kv-reuse-efficiency/implementation_notes.md` report 2,302,672,896 B and 2,246,049,792 B allocated, with zero active pages. They are historical idle observations, not active-chat evidence, and are not used as candidate savings.

The existing attention path consumes the runtime's BF16 `PageStorage` and the selected attention kernels. The prototype does not alter page ownership, lifetime, cancellation, or rollback, and it has no Metal-side decoder that can feed the same ordered BF16 values into either ordinary attention or decode. A byte-exact offline codec alone cannot establish unchanged attention output or logits. The measured Python timing is already disqualifying for using this prototype as a live decode path; a native Metal tile decoder would need a new exactness and performance study.

## Test sabotage record

The corruption test first passed with a deliberately changed stored CRC and reported `checksum mismatch`. I then temporarily disabled the CRC comparison and reran only `test_corruption_sabotage_fails_with_diagnostic`; the test failed with `CodecError not raised`. The CRC check was restored, and the full suite passed. Earlier development runs also exposed a directory-offset error and an exponent code that did not compress the fixture; both were corrected before recording the final result.

## Reproduction

From this directory, run the two commands above. To run any later model or GPU experiment on this machine, use the required serial runner at `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py`, one model at a time, with a separate build directory. No model/GPU job was launched for this report: there was no runtime candidate to compare, and no real active KV capture was used as input. No live service or product source was edited.

## Recommendation

Keep production BF16 KV unchanged. Reopen runtime work only after obtaining model-generated KV pages from a generated public test prompt and implementing a native bounded decoder in the real attention read path. Gate it on independently measured K and V payloads, allocator-rounded active bytes, OS physical footprint during generation, exact ordinary-attention and decode outputs/logits, greedy tokens, and interleaved baseline/candidate runs at supported context lengths. Current evidence supports only the runnable offline codec prototype, not deployment or a 32k/64k memory claim.
