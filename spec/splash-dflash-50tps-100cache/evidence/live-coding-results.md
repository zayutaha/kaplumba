# Live Hardware Coding Workload Benchmark

**Date:** 2026-10-31T12:18:43+05:30
**Host:** Apple M4 Pro (20 GPU cores, 24 GiB RAM, 273 GB/s)
**Server Port:** 18765
**Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS`
**DFlash Draft:** `Qwen3.8-Flash-Next-DFlash2` (523 MB)

## Benchmark Results

| Workload | Tokens | Gen Time (s) | TTFT (s) | Speed (tok/s) | Routed | Cache Hits (%) | Predictor Late | Admitted | Demand Read (MB) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Python Fibonacci | 128 | 7.22 | 6.636 | **17.73** | 57801 | 82.31% | 36559 | 2545 | 11547.38 |
| Python Binary Search Tree | 128 | 7.77 | 3.366 | **16.47** | 56194 | 81.63% | 46400 | 2480 | 11104.36 |
| Python Sorting Algorithms | 128 | 7.45 | 3.089 | **17.19** | 53246 | 82.21% | 46615 | 2265 | 10186.67 |

## Summary & Hardware Metrics
- **Average Decode Throughput:** 17.13 tokens/second
- **Average Compute-Ready Hit Rate:** 82.05%
- **Total Predictor Late Events:** 129574
- **Host Swap Growth:** 0 bytes (Verified via `sysctl vm.swapusage`)
