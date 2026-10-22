# T9 memory fit verdict

Date: 2026-10-22. Checkpoint: `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`.

The matrix used the same ignored Rust test harness in `memory-matrix-test.rs.txt`, forced loading, and the five total context lengths 1,024, 2,048, 8,192, 16,384 and 20,000 (prompt length `context - 1`, followed by one decode token). It reset after every context, dropped/reloaded the model, warmed decode and reset again. Normal desktop applications remained open. Every model process used `scripts/gpuq try --`; only one model was loaded at a time.

The current retained candidate was built from repository `e6eb7c25`; its executable SHA-256 is `8b07a53a6f86395fd5d13c752c0d191f0c4d8cd8b4f58cf2f938f165a7d60c5c`. The frozen pre-T6/T7 baseline was built from `fe2677a5cf10541928d706d7784836e11b209596`; its executable SHA-256 is `5a478bf4cf71dd260287db7f6d564f1f0ba57e020eb7fb8e506fd22f8b47dc39`. The first mistakenly labeled baseline build reused the main worktree and was discarded; the true baseline target was cleaned and rebuilt from the frozen worktree before this run.

| Context | Candidate prefill / decode | Frozen prefill / decode |
|---:|---:|---:|
| 1,024 | 11,607 ms / 92 ms | 11,606 ms / 78 ms |
| 2,048 | 24,442 ms / 80 ms | 24,475 ms / 83 ms |
| 8,192 | 108,406 ms / 156 ms | 108,504 ms / 90 ms |
| 16,384 | 237,543 ms / 251 ms | 237,776 ms / 280 ms |
| 20,000 | 302,162 ms / 283 ms | 302,414 ms / 316 ms |

These are single, non-interleaved runs with different starting OS pressure and accumulated swap. They are diagnostic numbers, not an accepted decode/prefill speedup. T10–T18 still require profiled, interleaved A/B controls.

At 20,000 tokens the candidate reported 16,077,854,436 B weights, 2,704,885,000 B KV, and 364,990,232 B scratch (19,147,729,668 B allocated). The frozen baseline reported the same weights and KV with 476,401,432 B scratch (19,259,140,868 B allocated). T6/T7 therefore reduced this measured allocation by 111,411,200 B; reset returned KV to 43,602,320 B while fixed scratch remained allocated. Reload, warmup and reset succeeded in both runs.

Admission in both runs reported `safe_context=0`, force override, `startup_demand=22,349,297,960 B`, and `requested_peak=26,063,660,092 B` against 25,769,803,776 B physical memory. The requested peak exceeds physical memory by 293,856,316 B before the configured reserve. Both runs fully locked 16,059,351,040 B on their initial load and reload, except the candidate's first load: 16,001,531,904 B locked with 57,819,136 B evictable (`errno=35`). That is an AC2 failure for the candidate run. The baseline acquired full locks.

External 500–700 ms host sampling observed new global swap-outs in both runs: candidate counter 191,447,288 → 191,465,336 (+18,048 pages, 73,924,608 B); frozen baseline 191,465,336 → 191,490,072 (+24,736 pages, 101,318,656 B). Free-memory pressure reached 6% in both, and sampled compressor pages peaked at 163,576 (candidate) and 167,760 (baseline). Swap-used fluctuated with OS reclamation and unrelated activity; in-process `/usr/bin/time -l` records were 3,494,950,544 B and 3,548,051,184 B peak footprint respectively, which do not reconcile with the 16 GB hot-lock ledger and ~19 GB model allocation. Treat those peak-footprint values as invalid for this run; no reliable process phys-footprint peak was obtained. The independent OS pressure/swap-out observations are sufficient to fail AC1.

**Verdict:** AC1 fails for both revisions because host pressure became critical and swap-outs increased during the measured matrix. Candidate AC2 also fails because its first load could not lock all selected hot pages. The retained allocation savings are real, but do not make this 20k desktop workload fit. Keep forced-load warning behavior; do not report memory acceptance or speed gains. The raw stdout/stderr and host samples are preserved beside this summary.
