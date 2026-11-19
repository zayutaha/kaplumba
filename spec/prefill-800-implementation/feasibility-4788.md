# Release decision for 800 input tokens/s

## Goal and decision

A customer pastes the fixed 4,788-token prompt into a fresh conversation on the existing M4 Pro. The first visible reply must arrive within 5.985 seconds, after the model is ready, with zero cached input tokens. Preserve the existing model, output, peak physical footprint and follow-up behavior. **The current implementation fails the time gate. No tested design qualifies for an 800 tok/s release.**

## Reproducible baseline

Splash source `deaa8906b1c8676001f9d7360fb4ce4c5776e60f`, verify all rows, 9,200M expert budget, existing launcher settings, greedy generation with seed 1 and a 48-token limit. Use the spec 64 paste generator with salt 41 and its summary instruction. The user-text SHA-256 is `6c2553fe7c4b6a9431ebeeacc9d1ca707bf37e2bb40529444be4d3ff8b5e207f`. The measured control returned 48 output tokens and raw-text MD5 `3b7122a3912d2895acbe898b6955e20a`, matching the historical output when hashed with the same encoding. A newly started server performs its normal warmup before each request. This measures a fresh prompt, with the machine's normal file-cache state. Product behavior, including the engine lock and live memory guard, is unchanged.

| Measurement | Result |
|---|---:|
| Five uninstrumented controls, median TTFT (min–max) | 12.244 s (12.173–12.250 s) |
| Median end-to-end input throughput | 391.1 tokens/s |
| Time that must be removed | 6.259 s |
| Native process physical disk reads through first visible output, two control measurements | 43.121 and 43.125 GB |
| Packed expert bytes requested in the traced first-token window | 42.306 GB |
| Distinct file bytes in those reads | 42.103 GB |
| Bytes saved by perfect elimination of duplicate reads in that window | 0.203 GB |

Times from the traced runs are diagnostic. The five-control median excludes them. A whole-request disk counter includes 48 output tokens and approaches 66 GB. Use the counter sampled at first output for prefill. All GB values above use decimal units. [Raw controls](evidence/paste4788/control.jsonl) · [Control I/O](evidence/paste4788/control-io.json) · [Traced request](evidence/paste4788/range-run.json) · [File range counts](evidence/paste4788/range-summary.json)

## Required data and arithmetic

The router chose ten experts per live row, in chunks of 1,664, 1,664 and 1,460 prompt tokens. The final layer routes one row per chunk under the existing last-row optimization. Totals are 2,250,390 routed uses and 22,099 distinct layer/expert combinations. The census excludes the separate shared expert. Multiplying each layer's distinct experts by its three packed projection sizes gives **44.955 GB of distinct required weight payload**. The size histogram reconciles to all 73,728 projection records in the local packed index.

The log reports an expert pool of 8,359 MiB. Under the present representation, even if that entire pool contained exactly the useful payload at request start, at least **36.190 GB** would still need to arrive from outside the pool. Treat that as a conditional payload bound. Extra retained copies elsewhere, file cache, weight format, and a changed distribution of memory between components affect its interpretation as physical disk traffic. The actual current first-token measurements above are independent of this estimate. [Census](evidence/paste4788/request-tiles.txt.gz) · [Payload calculation](evidence/paste4788/payload.py)

| Routed expert work | Current chunks | Ideal packing across all three chunks |
|---|---:|---:|
| Live rows | 2,250,390 | 2,250,390 |
| Logical 32-row tiles | 108,134 | 82,911 |
| Effective rows under eight-row rounding | 2,484,696 | 2,333,424 |

Perfect packing removes 151,272 rounded rows (6.09%) and 23.3% of logical tile descriptors. The rounded-row calculation models the eight-row tail path. It does not measure GPU duration, dispatch count, or data transfer time. The global eight-row diagnostic produced the same answer on the canonical prompt and took 14.356 s in one screening run. Its result gives no evidence for changing the default. A different merged implementation had previously saved 0.133 s on the smaller paste, regressed the larger paste and cost 599 MiB. [Tail diagnostic](evidence/paste4788/eight-row.json) · [Prior integrated merge results](p2-r9b/tasks.md)

## Disk-only replay on the actual packed file

The replay knows all future reads, removes duplicates, sorts by disk offset and does no model computation. The two coalescing settings produced exactly the same 11,516 reads. They are repeat measurements of one layout.

| Reader setup | Measurements | Seconds |
|---|---:|---:|
| 32 readers, shared file descriptor | 10 | 8.731 median (8.613–8.803) |
| 64 readers, shared file descriptor | 5 | 9.683 median (9.647–9.812) |
| 4, 8, 16 readers, shared descriptor | one each | 8.712, 8.896, 8.714 |
| 8, 32, 64 readers, independent descriptors | one each | 8.750, 8.705, 9.665 |
| Full contiguous 51.154 GB file, 64 readers | 3 | 12.292 median |

The fastest distinct-range run was **8.613 s**, or 4.888 GB/s. Even its storage-only throughput corresponds to just 556 prompt tokens/s. At this observed rate, 5.985 s fits **29.26 GB**. The current distinct read set needs to shrink by **12.85 GB (30.5%)**, or the design must demonstrate a higher effective rate. Perfect placement in 8,359 MiB would still leave 36.19 GB of payload, above this envelope. Calculations assume current weight encoding and pool size. The previous 7.71 GB/s synthetic assay used a different file/access pattern. It is insufficient evidence of 7.035 GB/s on these real ranges.

**Decision:** close the 800 target for implementations that keep the measured byte volume and replay speeds. An exact future design needs a demonstrated change to storage volume, effective read speed, or both, plus faster compute. A plausible first experiment would be a lossless representation specifically exploiting redundancy across expert weights: measure size, reconstruction and concurrent delivery on real packed expert bytes before changing the engine. Retire it if it misses the measured byte/time budget. No existing compression result warrants building that integration.

[32-reader runs](evidence/paste4788/replay32.txt) · [64-reader runs](evidence/paste4788/replay64.txt) · [Reader-count screen](evidence/paste4788/depth-screen.txt) · [Independent descriptors](evidence/paste4788/separate-fd.txt) · [Full file](evidence/paste4788/full-file.txt)

## Admission gates for a new implementation

1. **Demonstrate a storage path that fits.** For present distinct reads the required useful rate is **7.035 GB/s**. Even ideal placement within the reported pool requires **6.047 GB/s** if the remaining payload comes from disk. For any replacement design report actual distinct payload, extra alignment bytes, compressed bytes, resident bytes, and physical reads by first output. Replay its real sequence of ranges with unchanged content and expert memory. Give sorted, future-known replay as a favorable comparison. Stop a design whose best demonstrated storage-only time exceeds 5.985 s unless it identifies a measurable change to either bytes or throughput. Enforce the same start-of-request cache contract.
2. **Demonstrate a compute path that fits independently.** Capture the dense and routed operations for the same prompt. Replay the actual shapes, tile counts and quantization formats with weights supplied before timing, in bounded layer-sized working sets. Measure GPU alone and CPU/GPU together, including shared-memory contention and the wait until both finish. Compare intermediate results bitwise. Report the remaining serial work and the critical path. An older isolated profile attributed 4.945 s to dense projections and 4.475 s to routed experts. Those historical times prioritize experiments and cannot establish current integrated latency. Stop if the compute-only schedule exceeds the deadline and the design has no specific remaining work reduction. [Historical GPU profile](../ideas-25tps/64-radical-prefill-tests/evidence/x3/kernel-time-summary.md)
3. **Qualify one combined build.** Overlap between reads and compute counts once. Require actual request-to-first-output ≤5.985 s at the median over at least five interleaved control/candidate pairs. Verify the intended path executes, sabotage it and observe the intended identity test fail, revert, then run the existing intermediate, six-prompt, longer-paste and follow-up gates. Compare physical footprint via the OS and reject any peak increase under the confirmed spec. Store all individual measurements, output hashes and cache counts. Release only if the combined build passes.
4. **Park failed mechanisms.** Retain the default for global eight-row tiling. Deduplication alone recovers less than 0.5% of traced packed bytes. Do not credit a general-purpose compressor's hypothetical savings: the previous representative-sample assay found only 1.0091× weighted compression for its best tested lossless configuration. A new storage representation must demonstrate substantially fewer first-token bytes on this checkpoint, bit-exact reconstruction and decompression time concurrent with compute. [Codec assay](../ideas-25tps/64-radical-prefill-tests/evidence/x1/summary.txt)

Global feasibility remains open for a different exact design. These gates distinguish a verified decision about today's implementation from a prediction of a future speedup.
