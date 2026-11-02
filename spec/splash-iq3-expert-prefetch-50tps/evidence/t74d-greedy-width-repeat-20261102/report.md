# T7.4d.1 — repeated greedy verify-width comparison

Date: 2026-11-02. Six isolated native-server processes, alternating fixed2/fixed3/fixed2/fixed3/fixed2/fixed3. One model process at a time; all model processes stopped before the next launch.

## Fixed workload and profile

- Pinned IQ3_S target and DFlash layout; 83-token prompt, greedy temperature 0, seed 42, 128 output IDs, no cached prompt tokens.
- Same profile across arms: 9,200 MiB expert memory, INT8 KV, FP32 state, DFlash/refit 8, ARC, overlap, bounded read-ahead 1, prefetch limit 1, isolated single-lane blocks, 8 ahead readers, `F_NOCACHE=1`, staged tile.
- Only `SPLASH_VERIFY_ROWS` changed between fixed2 and fixed3.
- Rate uses native `/status` per-request deltas: emitted output IDs / decode wall; TTFT excluded. Every receipt reports exactly 128 output tokens, one completed request and zero active requests. No synchronous physical-device sampling was enabled.
- Splash source HEAD `a26a4184a91ebd3d992ebe801f81039880fc3086`; binary SHA-256 `c76315728f6f2ce8daba62031a7dd1a137d4b9f50c0c5c2a819547dd9719508b`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.

## Results

| Policy | Native tok/s (three alternating runs) | Median | Range | Ratio of summed output IDs / decode wall |
|---|---|---:|---:|---:|
| fixed2 | 11.1999, 11.1729, 11.2056 | 11.1999 | 11.1729–11.2056 | 11.1928 |
| fixed3 | 11.0896, 11.1199, 11.1108 | 11.1108 | 11.0896–11.1199 | 11.1068 |

Fixed2's ratio-of-sums is 0.77% higher. All six generated reasoning/content strings have the same SHA-256 `a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16` (715 bytes across 136 nonempty deltas). The difference is too small to call a useful performance result against historical run-to-run variation and does not change the ~11.2 tok/s operating point.

The final run's full `/status` snapshots confirm fixed2 and fixed3 were effective, not merely environment requests. Both emitted 128 IDs over 73 decode batches. Fixed2: 73 drafted, 54 accepted (0.7397 acceptance); fixed3: 111 drafted, 71 accepted (0.6396 acceptance). The larger verified width accepted more draft tokens, but its per-request decode wall was slightly longer (11,520.27 ms versus 11,422.85 ms). This illustrates why acceptance alone is not throughput.

The same final snapshots show 30.002 GB total ExpertStore source reads for fixed2 versus 32.408 GB for fixed3 (234.4 versus 253.2 MB/output). Fixed2 had 22.962 GB demand reads and 7.041 GB prefetch reads (3.717 GB useful, 3.323 GB unused); fixed3 had 26.824 GB demand reads and 5.584 GB prefetch reads (3.026 GB useful, 2.558 GB unused). These are source-path counters, not physical-device measurements. The streamed token table recorded 529,200 source bytes during fixed2 decode; its 62.7 ms aggregate stage duration is small, though neither counter substitutes for physical-device attribution.

ExpertStore's summed host callback `work_ms` was 7.943 s for fixed2 and 8.900 s for fixed3. This is callback duration, not exposed GPU wait: deferred host callbacks may overlap GPU dispatches. Do not subtract it from decode wall as a zero-gap ceiling. A follow-up trace-on attempt could not start because the prepared `.resolved` model bundle had been removed after server shutdown; no trace-on result was obtained.

## Limits and decision

Point-in-time system swap was 2,847.19 MiB before the six-run screen and 2,932.94 MiB after it (+85.75 MiB); no per-process physical-footprint peak was recorded. The native warning appeared during startup. No sampled-distribution exactness claim is made from these greedy tests. Keep the existing greedy adaptive policy; do not promote fixed2 from this sub-screen. Sampled fixed-width distribution review remains separate, and verify width is not a route from 11 to 50 tok/s.

Full raw SSE, receipts and final full status snapshots are in this directory. The raw bodies reproduce the text hashes above; receipts contain native token and decode-wall counters.
