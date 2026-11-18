# Plan
Two independent workers, different angles, disjoint worktrees (wt-66a, wt-66b from agent/radical-64a = installed build + SPLASH_OP_TRACE):
- I1 (agy, wt-66a): the GPU side. Dense projections (4.95 s, ~7 TFLOPS): fusion of projections sharing an input,
  q8_0 path specifics, layer-major scheduling, attention/GDN/HC fusion, the repack, command buffer and barrier overhead.
- I2 (Copilot, wt-66b): the system side. Overlap of SSD/CPU/GPU along the layer-major timeline (QwenTarget.hpp
  addPrefillLayers), expert ordering to start the GPU earlier, chunk size, first-layer startup, CPU ownership,
  memory-budget use (+500 MB) for prefetch.
The coordinator verifies the top ideas against the code, then specs experiments.
