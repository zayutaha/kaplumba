# Qwen4 local offload

Serve Unsloth Qwen4-35B-A3B UD-Q4_K_XL with its bundled IQ4_NL n-gram table on the existing M4 Pro. Optimize prompt and generation throughput under 12,000,000,000 bytes of active process memory, using Splash Strata and relevant llama.cpp/oMLX forks as read-only references. The target is at least 90 generated tokens/s and 800 prompt tokens/s, with exact greedy output preserved.

## Restrictions

- Preserve the selected checkpoint and BF16 KV. Run only one model at a time.
- Use local SSD and the existing hardware. A GPU allocation limit alone does not satisfy the process memory limit.
- Keep the existing Studio model selection until a profile is verified.
- T6ac was research-only and is complete. For T6ab, controlled mapping probes and a guarded Qwen4 validation load are authorized. Preserve the current Studio model selection; stop the active Inkling process temporarily only if needed to avoid two models sharing memory, and restore it after validation.
- A separate oMLX route requires a compatible MLX checkpoint and evidence it fits.
- Do not claim success by weakening exact-output checks, changing model weights, quantizing KV, or exceeding the 12 GB process footprint limit.

## Requirements and acceptance

1. Download and check both GGUF shards against the pinned source hashes.
2. Check Qwen4 loading and text generation with SSD n-gram reads and cache sizes from disabled through bounded.
3. Measure active physical footprint, resident pages, swap, first-token latency, prefill throughput and generation throughput. Reject runs above 12 GB and compare repeated runs on identical prompts. Include a higher-residency reference only if it fits the same hardware and the user authorizes the larger limit.
4. Compare built-in MTP, compatible DFlash2, and prompt-token n-gram drafts with ordinary greedy decoding. Require identical target token IDs and count draft memory under the same 12 GB cap. The model's bundled Engram table and llama.cpp's prompt-token n-gram draft are distinct mechanisms.
5. Save the fastest passing profile and compare greedy output with the matching target. Confirm whether oMLX can meet the cap independently.
6. Keep optimizing until both speed targets are met or a measured hardware/software limit is established; report the gap and evidence rather than treating an intermediate profile as completion.
7. Screen llama.cpp's CPU-share behavior on expert-cache misses and its `none` and direct-I/O load modes as separate, guarded candidates; accept any only if it stays within the same footprint cap and preserves exact greedy token IDs.
8. Use Splash, Strata and relevant llama.cpp forks as references for bounded expert residency, streamed reads, lookahead and prompt scheduling. Treat their measurements as hypotheses until reproduced on this checkpoint and this Mac.
9. Continue one-setting-at-a-time long-prompt tuning against the pinned balanced profile; do not infer transfer from a fork's different model, quantization, or hardware.
10. Screen a small bounded expert cache only in combination with the best verified MTP2/eight-layer profile; count its active allocation under the same process guard.
11. Expose the verified local GGUF profile as a selectable model in Splash Studio through llama.cpp. Keep Inkling as the current selection until the user selects Qwen4; do not download or convert another model as part of this integration.
12. Recheck the available DFlash2 draft on the fixed semantic prompt against the fastest exact MTP2 profile; keep it only if all greedy token IDs match and paired speed improves under the 12 GB cap.
13. Compare the balanced MTP2/eight-layer profile against nine GPU-resident MoE layers and a higher prompt-only thread count on the 13,815-token prompt; preserve all generated IDs and keep a candidate only when its prompt/generation trade improves the intended balanced target (T6z, T6aa).
14. Enforce the 12 GB active-memory ceiling against the model process's resident pages, including clean file-mapped weights. Report resident bytes separately from charged `phys_footprint`; a low charged footprint cannot mask resident model pages. Calibrate the sampler against a controlled process and `vmmap -summary`, break the test path to prove it fails, then validate the guard against a real Qwen4 load. If resident use exceeds the cap, refuse/stop the load before generation; do not increase the cap (T6ab).
15. Produce an evidence-backed, ranked technical plan for closing the remaining 90 generated tok/s / 800 prompt tok/s gap without output-quality loss or exceeding the 12 GB process cap. This pass is research-only: no model loads, benchmarks, Studio selection changes, or deployments.

## Open questions

None for implementing and screening the 12 GB path.
