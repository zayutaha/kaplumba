# implementation notes — spec/ideas-25tps/50

## Coordinator facts (2026-11-16)
- Baseline op times: evidence/optimes-t3-em2048x3.txt (spec 49 evidence/t3). Param counts: bench/ggufls.py
  `python3 -I bench/ggufls.py <shard1.gguf>`; shard 1 at
  `~/Library/Application Support/Splash/models/.resolved/7dd3f727…/target/…-00001-of-00002.gguf`.
- Expert shape: hidden 2560, expert intermediate 640, 512 experts, 10/token, 48 layers; expert ≈ 2.05 MB IQ3_S.
- ANE FFN split (runtime/ops/AneFfn.hpp) is W8A8 requantization → forbidden. Killed.
- Pre-repacked expert file on SSD → killed (21 GB free disk; plane layout +18% bytes; decode reads same file).
- Existing tools: dev/benchmarks/gguf_projection_benchmark.mm, gguf_moe_benchmark.mm, dev/tools/kernel_identity.py.
- Prefill tile constants: runtime/metal/abi/Gguf.h:13-30 (64 cols, 32 rows/simdgroup, 4 simdgroups, step 64).
