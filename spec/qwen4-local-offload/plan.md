# Plan

Use the checkpoint revision 85a51187d937d87d799be9a10fa30732ee31432c. The second GGUF is the n-gram table. Run a current Qwen4-capable llama.cpp build with mmap and lazy n-gram rows, CPU-backed experts and a configurable GPU expert cache. Preserve BF16 KV, start with a single request and short context, and test both prefill and generation. Use the existing macOS process footprint sampler to terminate an over-limit run. Consult host swap and resident-pages diagnostics to detect pressure hidden by file-backed mappings.

Screen expert placement and cache sizes before changing model math. Use one engine process per run, manually serialize model loads and repeat contenders interleaved. Record whether the locally available oMLX build supports this family and whether its native MLX checkpoint can stream experts as well as n-gram rows. Do not download a duplicate MLX checkpoint unless its memory path is viable.

Requirements 1 → T1, 2 → T2/T3, 3 → T3, 4 → T3/T4.
