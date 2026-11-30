# Shipped verify modes, 2026-11-30

Same exact Inkling weights, shipped Splash build, 65,536 context, BF16 KV, 8 GiB expert setting. Sampled 256 tokens at temperature 1, top-p 1, top-k 50, seed 1. Alternated startup settings on one backend at a time.

| Arm | Prose tok/s | Code tok/s | Prose ms/cycle | Code ms/cycle |
| --- | ---: | ---: | ---: | ---: |
| Auto 1 | 49.99 | 53.41 | 40.97 | 41.32 |
| All 1 | 48.27 | 53.76 | 54.11 | 61.06 |
| Auto 2 | 52.08 | 53.46 | 39.64 | 42.00 |
| All 2 | 47.45 | 55.92 | 55.06 | 58.69 |

All raised per-cycle output, but added 32–48% to cycle time in the paired runs. Prose regressed in both pairs. The small code improvement does not close the gap to 100 tok/s. Reject this setting for deployment. Auto Studio restored and confirmed ready on port 18821 with the original target and build.

Reproduce during an authorized idle test window from the repository root with:
`zsh spec/inkling-performance-100tps/bench/verify_rows_screen.zsh <new-scratch-directory>`.
The script stops the regular model, runs the four arms on loopback port 9322, and restores Studio on exit.
The first transition attempt showed that terminating the external lock wrapper alone did not signal its API child. The test child was cleaned up before the regular backend became ready. The final harness terminates the API child and waits for the wrapper before opening the next arm. The four recorded arms ran with the mode and build checks enabled. No prefilling or memory acceptance is inferred from this short screen.
