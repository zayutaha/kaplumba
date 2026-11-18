# Tasks
- [x] X1 storage assay (Copilot via cxjob, STATUS OK). Lossless c = 1.009x (best zlib+shuffle; per-field byte entropy
  7.7-7.9 bits/byte on codes, so even an ideal order-0 coder gives ~1.02x). SSD ceiling with decoder running: 7.71 GB/s
  (4 MiB, 64 threads, F_NOCACHE, 57 GB). All 3 Fable gates FAIL: (3.25+49.951/1.009)/7.71 = 6.84 s. Caveats: one run
  per config (not 5), no ri_diskio confirmation in the standalone tool (57 GB > 24 GiB RAM, F_NOCACHE). Uncompressed
  46.3 GB / 7.71 = 6.01 s > 5.985 s, so storage alone rules out 800 for a fresh paste5k under current rules.
- [x] X2 (agy; run 1 invalid: agy shells run at nice 5 → E-cores, and rowBlock 512 re-dequantizes; run 2 fixed with
  QOS_CLASS_USER_INTERACTIVE + rowBlock=M; evidence/x2/summary.txt). Production m32l routed experts at 2048 rows:
  G = 5.6-5.8 TFLOPS, unchanged (±0.4%) while the CPU runs whole exact jobs. CPU whole jobs: C = 1.6-1.75 TFLOPS,
  -3.5..+8% when concurrent. Bitwise CPU==GPU on 4 tensors x 2 layers, shift sabotage caught.
  DERIVED balance (expert 22.12 TF on GPU, dense 34.5 TF split GPU 7.1 / CPU 1.65, non-matrix GPU 2.2 s):
  T ≈ 8.9 s; with experts at 7.0 TFLOPS ≈ 8.3 s; minus slot copy/convert ≈ 7.8 s. 6.8 s needs C ≈ 2.4+ AND perfect overlap.
  Side finding: rowBlock=M (one dequant pass) instead of 512 may speed the accepted P3.1 CPU split.
- [x] X3 per-kernel trace (Copilot wrote code; coordinator fixed build + ran; wt 35a5ac7). evidence/x3/kernel-time-summary.md: routed experts 4.48 s @4.94 TFLOPS, dense 4.95 s, slot copy 0.65 s, attention 0.61, GDN 0.39, HC 0.39. Copilot could not run gpujob (approval prompt).
