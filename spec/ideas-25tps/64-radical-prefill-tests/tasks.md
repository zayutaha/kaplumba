# Tasks
- [x] X1 storage assay (Copilot via cxjob, STATUS OK). Lossless c = 1.009x (best zlib+shuffle; per-field byte entropy
  7.7-7.9 bits/byte on codes, so even an ideal order-0 coder gives ~1.02x). SSD ceiling with decoder running: 7.71 GB/s
  (4 MiB, 64 threads, F_NOCACHE, 57 GB). All 3 Fable gates FAIL: (3.25+49.951/1.009)/7.71 = 6.84 s. Caveats: one run
  per config (not 5), no ri_diskio confirmation in the standalone tool (57 GB > 24 GiB RAM, F_NOCACHE). Uncompressed
  46.3 GB / 7.71 = 6.01 s > 5.985 s, so storage alone rules out 800 for a fresh paste5k under current rules.
- [ ] X2 whole-job CPU/GPU concurrency (agy via cxjob, worktree wt-64b from 5d37493 + E2 harness diff)
- [x] X3 per-kernel trace (Copilot wrote code; coordinator fixed build + ran; wt 35a5ac7). evidence/x3/kernel-time-summary.md: routed experts 4.48 s @4.94 TFLOPS, dense 4.95 s, slot copy 0.65 s, attention 0.61, GDN 0.39, HC 0.39. Copilot could not run gpujob (approval prompt).
