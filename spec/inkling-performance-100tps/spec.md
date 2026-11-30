# Inkling: 100 tok/s decode, 1,000 tok/s prefill, 8 GB non-KV memory

## Goal

Raise sampled decode to at least 100 tokens/s and cold prompt processing to at least 1,000 tokens/s through 16K prompts, while reducing active Studio memory excluding KV to no more than 8,000,000,000 bytes. Keep the currently served Inkling 2 Mini model, exact weight files and values, BF16 KV values and precision, sampling distribution, and answer behavior. Use the existing M4 Pro and Studio stack. Investigate and implement evidence-backed software changes until all targets are met or a measured lower bound proves the combined targets infeasible under these constraints.

## Non-goals / restrictions

- Do not use additional hardware, cloud inference, or another machine. This setup has only been tested on an M4 Pro.
- Do not change model weights, quantization, KV values, sampler distributions, or user-visible reasoning behavior to gain speed.
- Active non-KV memory must include the complete Studio/backend stack and resident model-weight pages, including file-backed pages in the OS cache; subtract only measured KV allocation. The cap is 8,000,000,000 bytes during inference. Do not count virtual address space as resident memory or double-count shared pages.
- Do not change the 8 GiB expert-memory setting during the initial read-only research. Any later change must be within the total non-KV cap and must pass the combined speed and quality gates.
- Do not run two model processes or let research workers load a model. Use the already-running process for coordinator benchmarks; honor engine exit 75 as busy.
- Do not use llama.cpp as the inference target; benchmark the existing Splash engine/model.
- Any speculative decode must be verify-gated and greedy-identical or distribution-exact.
- Preserve the existing web UI and chat behavior. No unverified edits to weights, cache format, or serving settings.

## Requirements

1. Record the current installed model identity, engine/build, settings, per-process memory limit, measured stack memory, KV allocation, and reproducible baseline before changing performance code. Establish a non-double-counting method for resident model pages and the gateway/backend stack. Refresh the old baseline whenever serving context/configuration differs from the current process.
2. For decode, benchmark sampled 256-token generations on prose, code, and an 8K follow-up prompt, using three seeds for each case. Every measured sample must be at least 100 tok/s.
3. For prefill, measure 1K, 2K, 8K, and 16K prompt lengths three times each. Every sample must be at least 1,000 prompt tok/s; include the context length, cache hit/miss, and TTFT.
4. Measure active stack physical memory and KV allocation at matching prompt lengths. For every candidate, `active stack memory - KV allocation` must be at most 8,000,000,000 bytes, with resident model-file pages included exactly once.
5. Preserve model and KV values. Candidate math must pass the repository's reference/exactness gates; measure against the same build/configuration using interleaved A/B runs and report spread.
6. Profile before choosing hot-path edits. Review existing `spec/ideas-25tps` results and avoid repeating killed ideas without new evidence. Keep experimental edits isolated and reversible.
7. Keep the Studio service healthy and verify that a browser request still uses the tested Splash engine and exact same model after integration.

## Acceptance criteria

- All 9 sampled decode runs (3 prompt cases × 3 seeds) are at least 100 tok/s.
- All 12 prefill runs (4 prompt lengths × 3 repeats) are at least 1,000 prompt tok/s.
- At each prompt length, peak active stack memory minus measured KV allocation is at most 8,000,000,000 bytes. The measurement includes resident model-file pages and does not double-count shared pages.
- Exactness/quality gates pass, the Studio chat still works, and one model process is active.
- Evidence includes exact commands, prompts/seeds, build/config identifiers, per-run JSON/logs, medians/spread, and `phys_footprint` measurements.

## Open questions

None. Target the currently installed `local/inkling-2-mini` model and its verified weight identity. Keep the existing BF16 KV precision, exact weights, sampler distribution, and answer behavior. The 8,000,000,000-byte limit applies to active whole-stack memory with only KV bytes subtracted.

The first decode candidate screens Splash's shipped `--verify-rows all` against `auto`. Keep the same engine, model, BF16 KV, sampler, expert cap and remaining limits. Run one backend at a time in an idle test window. This short screen can reject a candidate. Deployment still requires the full existing acceptance criteria.
