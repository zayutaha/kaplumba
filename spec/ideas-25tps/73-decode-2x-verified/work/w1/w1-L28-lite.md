# L28 (literature) — CPU P-cores (SME/AMX/NEON) as a second compute engine for arriving experts

## Verdict: ZERO surviving ideas.

## Literature surveyed (each is "exact" in the paper's sense = same math, no pruning/quantisation)
- **Fiddler — CPU-GPU Orchestration for Fast MoE Inference** (Kamahara et al., ASPLOS 2024). Offload all experts to CPU memory; run cold experts on CPU concurrently with GPU's hot experts; expert prefetch + scheduler. Closest method to L28. Its win needs a GPU that would otherwise idle while CPU computes cold experts; here the GPU MoE kernel already occupies the cycle (16.68 ms/cycle @15 GB, FACTS.md:43) and whole-layer CPU dense runs ~4x slower than GPU (SIXTY_LOG.md:406). Its CPU path changes FP accumulation -> not bitwise.
- **PowerInfer / PowerInfer-2** (SOSP 2023 / OSDI 2024). GPU-CPU cooperative inference, block-granular flexible matrix split, neuron clusters — but it exploits ReLU activation sparsity (~10% neurons active). Gemma 4 routed experts have no such exploitable activation sparsity; premise absent.
- **LLM in a Flash** (Almarani et al., 2023/2024). Stream from flash, "row-column bundling" for contiguous reads, keep hot neurons in DRAM. Same sparsity premise; its actual contribution is read layout (L30/E lens), not CPU compute.
- **MoE-Infinity** (SIGMOD 2024), **fMoE** (2024), **MoE-Lightning** (2024). Segment/block-level expert caching, activation-aware proactive prefetch, GPUDirect-style overlap. Fine-grained/partial residency is already dead here (L05; D15 KILL, SIXTY_LOG.md:135-141) and proactive prefetch is dead (D30, FACTS.md:26; 72 T07 KILL).
- **EdgeMoE** (MLSys 2023), **Klotski** (2024). Expert-wise bitwidth adaptation / operator replacement — lossy, violates WORKER-RULES.md:4.
- **ggml / llama.cpp SME and Apple Accelerate BNNS-SME (M4 P-core matrix unit)** — hardware primitive, not a method. No SME/AMX/BNNS match in `wt-59-t4i/crates` (grep this session returned none); P17 notes only an experimental default-off CPU SME path in `splash-exact`, already P-core QoS (SIXTY_LOG.md:412-413). Production already uses 2 sgemm workers = 2 SME units, saturating at 3.23 TFLOPS (measured microbench, SIXTY_LOG.md:394-399); further CPU gain is panel-memory-bound.

## Three hard barriers
1. **Exactness (decisive).** Every literature method computes expert math on a different unit with a different accumulation order. This project requires token-identical greedy and an identical sampled distribution (WORKER-RULES.md:4). The one such idea actually built here — P16/T19d "CPU takes whole layers of dense projections" — was BUILT and REJECTED: wrong md5 AND non-deterministic ("a race or a hazard, not rounding", SIXTY_LOG.md:401-407). L28's "fixed order" removes the race, not the cross-hardware FP mismatch. Literature "exact" != this project's exactness.
2. **Dead list.** P15: both P-cluster SME units already used, saturates at 2 threads, further gain panel-memory-bound (SIXTY_LOG.md:394-399). P17/D18: reader threads already self-assign P-core QoS, repacks are GPU Metal kernels (CPU only does raw copies), only 4 E-cores (SIXTY_LOG.md:409-414, 157-162). README item 15 "cpu-experts-on-arrival" is L28 verbatim ("idle CPU cores finish straggler parts as reads land"), still gated on a CPU matvec bench that never produced a win (README.md:19,39).
3. **Gain bound (DERIVED from FACTS).** Even idealising perfect, free CPU compute that removes the entire 16.68 ms MoE kernel @15 GB (FACTS.md:43): @15 GB cycle 123.41 -> 106.73 ms, tok/s 15.24 -> 17.61 (tau 1.88; FACTS.md:41). That is ~+16%, at 15 GB not the 10.7 GB target, and far below 24.4. The frame model's fixed term G = 32.73 ms/cycle with overlap o ~ 0 today (FACTS.md:131,133) means moving GPU kernels to a ~4x slower CPU would *increase* G. Bytes/token are unchanged (472.6 MB, FACTS.md:14), so the frame still demands <=174-185 MB/token (FACTS.md:33,144), which CPU compute cannot supply.

## Closest candidate, killed (one idea record, for the record)

### IDEA — CPU compute arriving experts on P-core SME in fixed order
- lens / stance: L28 / literature (Fiddler-style CPU-GPU orchestration on arriving experts).
- mechanism: as each expert read lands in the arena, a deterministically ordered work queue dispatches its matvec (gate/up/down) to the 2 P-core SME units; results land in a fixed-size partial buffer and are combined in a fixed order; GPU consumes ready results instead of running its MoE kernel.
- exact because: NOT exact. Different device/accumulation order breaks bitwise identity; the only built variant (P16/T19d) produced a wrong md5 and non-deterministic output (SIXTY_LOG.md:401-407). Fixed order fixes determinism but not rounding. Fails WORKER-RULES.md:4.
- memory delta: a fixed partial buffer (8 rows x 48 layers x hidden, GUESS <20 MB); total stays <=10.7 GB, but no gain to offset it.
- gain arithmetic: idealised ceiling ~+2.4 tok/s at 15 GB (17.61 vs 15.23, DERIVED from FACTS.md:41,43) = ~+16%, far short of 24.4 tok/s; realistic <=0 given P15/P16 kills.
- dead-list check: P16 (built + rejected), P15 (SME saturated), P17/D18 (readers already P-core, repacks are GPU kernels). Claimed changed condition = "decode CPU is less busy than prefill" — unverified and moot given P16's exactness failure.
- cheapest offline test: none needed to kill — P16 already built and failed exactness; a bitwise diff of one CPU-SME expert matvec vs the Metal kernel would reconfirm (kernel microbench, no full chat run).
- confidence: high that it is dead; low that any gain exists.

## Conclusion
No L28 idea survives the exactness rule, the dead list, or the gain bound. Recommend treating "CPU as a second compute engine" as closed for spec 73. The productive levers are C-lens overlap (L17-L24) and bytes-per-token reductions, not moving matvec onto P-cores.
