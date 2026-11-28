# Inkling 100 tok/s decode and 1,000 tok/s prefill

## Goal

Raise sampled decode to at least 100 tokens/s and prompt processing to at least 1,000 tokens/s through 16K prompts on the existing M4 Pro, while keeping the current model, exact weights, exact KV values, current memory ceiling, and answer quality. Measure the installed Inkling model and Studio path, then make verified software changes until the targets are met or the measured hardware/code ceiling is documented.

## Non-goals / restrictions

- Do not use additional hardware, cloud inference, or another machine.
- Do not change model weights, quantization, KV values, sampler distributions, or user-visible reasoning behavior to gain speed.
- Do not exceed the current measured `phys_footprint` baseline at matching prompt lengths; do not increase the 8 GiB expert-memory setting.
- Do not run two model processes or let research workers load a model. Use the already-running process for coordinator benchmarks; honor engine exit 75 as busy.
- Do not use llama.cpp as the inference target; benchmark the existing Splash engine/model.
- Any speculative decode must be verify-gated and greedy-identical or distribution-exact.
- Preserve the existing web UI and chat behavior. No unverified edits to weights, cache format, or serving settings.

## Requirements

1. Record the current installed model identity, engine/build, settings, per-process memory limit, measured physical footprint, and reproducible baseline before changing performance code.
2. For decode, benchmark sampled 256-token generations on prose, code, and an 8K follow-up prompt, using three seeds for each case. Every measured sample must be at least 100 tok/s.
3. For prefill, measure 1K, 2K, 8K, and 16K prompt lengths three times each. Every sample must be at least 1,000 prompt tok/s; include the context length, cache hit/miss, and TTFT.
4. Measure `/usr/bin/time -l` physical footprint at matching prompt lengths. No candidate may exceed the current baseline footprint or the configured 8 GiB expert-memory cap.
5. Preserve model and KV values. Candidate math must pass the repository's reference/exactness gates; measure against the same build/configuration using interleaved A/B runs and report spread.
6. Profile before choosing hot-path edits. Review existing `spec/ideas-25tps` results and avoid repeating killed ideas without new evidence. Keep experimental edits isolated and reversible.
7. Keep the Studio service healthy and verify that a browser request still uses the tested Splash engine and exact same model after integration.

## Acceptance criteria

- All 9 sampled decode runs (3 prompt cases × 3 seeds) are at least 100 tok/s.
- All 12 prefill runs (4 prompt lengths × 3 repeats) are at least 1,000 prompt tok/s.
- At each prompt length, peak physical footprint is no higher than the matching pre-change baseline; expert memory remains at or below 8 GiB.
- Exactness/quality gates pass, the Studio chat still works, and one model process is active.
- Evidence includes exact commands, prompts/seeds, build/config identifiers, per-run JSON/logs, medians/spread, and `phys_footprint` measurements.

## Open questions

None. Target the currently installed `local/inkling-2-mini` model; confirm its resolved weight identity and runtime settings in the baseline task before implementation.
