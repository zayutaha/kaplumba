# T8c: DFlash2 on semantic prompt (2026-12-05)

Four interleaved 256-token greedy runs used the same 56-token semantic prompt, UD-Q4_K_XL target, BF16 KV, 2K context, batch/ubatch 2048/1024, mmap/lazy loading, no repack, no expert cache, `--n-cpu-moe 32`, and the 12 GB guarded-command limit. A = MTP2 (`draft-mtp`, max 2); B = Qwen4 DFlash2 (`draft-dflash2`, max 7, 764 MB BF16 draft).

| Arm | PP tok/s | TG tok/s | TTFT | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| MTP2 A1 | 4.67 | 15.89 | 11.99 s | 146 / 216 |
| DFlash2 B1 | 4.03 | 6.43 | 13.92 s | 135 / 823 |
| MTP2 A2 | 5.22 | 16.01 | 10.74 s | 146 / 216 |
| DFlash2 B2 | 3.77 | 6.20 | 14.86 s | 135 / 823 |

MTP2 medians: 4.95 PP / 15.95 TG / 11.37 s TTFT. DFlash2 medians: 3.90 PP / 6.32 TG / 14.39 s TTFT. DFlash2 is 60% slower in generation, 21% slower in prompt processing, and 27% slower to first token on this prompt.

Both DFlash2 runs match each other, but differ from the no-draft greedy control at generated token index 10 (0-based; token 11). Both MTP2 runs match the no-draft control. Reject DFlash2 for speed and exact-output mismatch.

Each run stayed alive to complete all 256 tokens under the active 12,000,000,000-byte process guard. Shutdown was by SIGTERM to the guard wrapper, so these logs do not contain its final sampled peak line; no run tripped the guard. Raw probe IDs, timing JSON and server logs are saved beside this report.
