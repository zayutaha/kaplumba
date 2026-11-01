# T7.3x — Direct no-cache read bandwidth screen

Date: 2026-11-02 local. This was a storage-only diagnostic: no model process or GPU was loaded. The test used the two existing IQ3_S GGUF shards on internal `disk0` (APFS, Apple SSD AP0512Z), opened read-only with macOS `F_NOCACHE`. The harness issues deterministic, nonrepeating 1 MiB aligned `pread` extents at a coprime-stride permutation across the combined shards. It measures bytes divided by monotonic elapsed time. This approximates random expert-source reads; it does not replay exact layer/expert extents or include Metal staging/repack.

## Results

| Workers | Bytes read | Elapsed | Throughput |
|---:|---:|---:|---:|
| 32 | 8 GiB | 2.566028 s | 3.3476 GB/s |
| 8 | 4 GiB | 1.301578 s | 3.2998 GB/s |
| 16 | 4 GiB | 1.280813 s | 3.3533 GB/s |
| 64 | 4 GiB | 1.275683 s | 3.3668 GB/s |

For the 8/16/64 sequence, the whole-device IOKit counter rose by `12,888,956,928 B` while the three harness calls read exactly 12 GiB; the difference is about 3.9 MiB of other/background reads over the sampler window. Sum of harness call times was 3.858074 s, or 3.3408 GB/s using the device counter delta. Swap was `2,895.56M` before and after. The direct 32-worker 8-GiB arm independently gives 3.3476 GB/s. Reader scaling from 8 to 64 changes throughput by only 2.0%.

## Implication and limits

The physical device sustains about 3.35 GB/s on this synthetic 1 MiB no-cache random-read stream. This exceeds the prior model-window observation of about 2.65 GB/s, so some device bandwidth is unused in the full decode path, but the measured headroom is only about 26%, nowhere near the multi-fold increase needed to avoid reducing expert-source bytes. At 3.35 GB/s, 50 output tokens/s permits at most 67 MB/output if every source byte reaches storage. The separate paired route trace reports 206 MB/output of native non-spec source extents; the separate T7.3e service trace reports 297 MB/output of ExpertStore demand counters. Those are different captures and byte scopes, so the implied 67.5% and 77.4% reductions are conditional budgets, not proof of physical per-request traffic.

This screen rejects a simple increase from 32 to 64 global pread workers as a likely 4–5× throughput route. It does not reject asynchronous Metal I/O or earlier demand hiding, and it does not establish an exact production read ceiling. The next runtime work must reduce source bytes or prevent them from landing on the critical path; minor concurrency tuning cannot satisfy the 50 tok/s budget.

## Reproduction

```sh
clang -O3 -Wall -Wextra -Werror -pthread \
  spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/iq3-read-bandwidth.c \
  -o /tmp/iq3-read-bandwidth
/tmp/iq3-read-bandwidth SHARD1 SHARD2 32 8
/tmp/iq3-read-bandwidth SHARD1 SHARD2 8 4
/tmp/iq3-read-bandwidth SHARD1 SHARD2 16 4
/tmp/iq3-read-bandwidth SHARD1 SHARD2 64 4
```

Harness SHA-256: `0e2012c03c765fad7f42a52d85d112edb2456adcf3d891352d182cff7a11fd0b`.
