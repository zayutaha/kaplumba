# Live Hardware Coding Workload Benchmark

**Date:** 2026-10-31T12:45:37+05:30
**Host:** Apple M4 Pro (20 GPU cores, 24 GiB RAM, 273 GB/s)
**Server Port:** 18765
**Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`
**DFlash Draft:** `Qwen3.8-Flash-Next-DFlash2` (523 MB)

## Benchmark Results

| Workload | Tokens | Gen Time (s) | TTFT (s) | Speed (tok/s) | Routed | Cache Hits (%) | Predictor Late | Admitted | Demand Read (MB) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Python Fibonacci | 128 | 10.65 | 3.560 | **12.02** | 92100 | 78.00% | 4785 | 3299 | 24673.36 |
| Python Binary Search Tree | 128 | 10.85 | 3.363 | **11.80** | 93754 | 78.13% | 4724 | 3360 | 25101.06 |
| Python Sorting Algorithms | 128 | 10.74 | 3.388 | **11.92** | 94748 | 80.00% | 5706 | 3130 | 22443.97 |

## Summary & Hardware Metrics
- **Average Decode Throughput:** 11.91 tokens/second
- **Average Compute-Ready Hit Rate:** 78.71%
- **Total Predictor Late Events:** 15215
- **Host Swap Growth:** 0 bytes (Verified via `sysctl vm.swapusage`)
