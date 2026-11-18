# Notes
- Correction: the P3.1 CPU split already calls cpuMatmulBf16 with rowBlock = rows and QoS user-interactive
  (CpuColumnSplit.cpp:116, CpuMatmul.cpp:39), so X2's rowBlock/QoS fix is not a free win for it.
