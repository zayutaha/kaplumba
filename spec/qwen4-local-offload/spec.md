# Qwen4 local offload

Serve Unsloth Qwen4-35B-A3B UD-Q4_K_XL with its bundled IQ4_NL n-gram table on the existing M4 Pro. Optimize prompt and generation throughput under 12,000,000,000 bytes of active process memory. Start with llama.cpp and evaluate oMLX's offload path against the same limit.

## Restrictions

- Preserve the selected checkpoint and BF16 KV. Run only one model at a time.
- Use local SSD and the existing hardware. A GPU allocation limit alone does not satisfy the process memory limit.
- Keep the existing Studio model selection until a profile is verified.
- A separate oMLX route requires a compatible MLX checkpoint and evidence it fits.

## Requirements and acceptance

1. Download and check both GGUF shards against the pinned source hashes.
2. Check Qwen4 loading and text generation with SSD n-gram reads and a bounded expert cache.
3. Measure active physical footprint, resident pages, swap, first-token latency, prefill throughput and generation throughput. Reject runs above 12 GB and compare repeated runs on identical prompts. Include a higher-residency reference only if it fits the same hardware and the user authorizes the larger limit.
4. Save the fastest passing profile and compare greedy output with the matching target. Confirm whether oMLX can meet the cap independently.

## Open questions

None for implementing and screening the 12 GB path.
