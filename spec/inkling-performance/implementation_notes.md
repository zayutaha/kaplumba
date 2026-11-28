# Implementation notes

## User-confirmed scope (2026-11-28)

- Decode: every sampled 256-token run must reach at least 60 tok/s for prose, code, and an 8K multi-turn follow-up; seeds 1234, 31415, and 27182; temperature 0.7, top-p 0.95, top-k 20.
- Prefill: at least 1,000 prompt tok/s at 1K, 2K, 8K, and 16K, three repeats at each size, measured after model load. Report TTFT separately.
- Preserve exact target and drafter weights and exact KV. No KV quantization.
- Measure CPU-memory and internal-SSD expert offload. Minimize/report physical footprint while meeting both speed targets.
- Existing Studio web chat must stream, stop/cancel, and continue multi-turn through 16K context.
- User authorized stopping the already-running Qwen service for this benchmark.

## Pinned model files

- Target `~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`: 11,425,259,648 bytes; SHA-256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
- Drafter `~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf`: 404,128,576 bytes; SHA-256 `7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48`.
- Computed by `shasum -a 256` on 2026-11-28; files were only read for hashing, not loaded into an inference process.

## Initial evidence

- Current native Splash baseline (see prior investigation logs under `~/.kaplumba/gpujobs/logs/`): sampled short prose 63.6–67.1 tok/s and code 74.3–101.2 tok/s. The 8K follow-up with automatic row selection returned 46.6, 51.7, and 53.7 tok/s across the three seeds. The long-context gate is not met.
- Captured 8K follow-up, fixed verifier-width replay: width four averaged 56.1 tok/s versus 50.7–50.8 for width eight; automatic policy measured 50.8. This was a diagnostic replay, not a shipped setting or full UI run.
- Four-row attribution replay: five fused cycles averaged 45.299 ms, 3.60 output tokens/cycle, and 45.64 ms wall per cycle. Expert gate/up and down kernels were about 44.5 ms; relative attention was about 6.2 ms at the captured 8K position.
- oMLX 0.8.3 reference run used a different `mlx-community/Inkling-2-Mini-oQ3e-mtp` checkpoint, so it is not an exact target comparison. Its sampled runs were 35.7–43.0 tok/s; 8K cold first-turn TTFT was 19.28 s for 8,088 prompt tokens (~419 tok/s including endpoint overhead); sampled process peak physical footprint was 18,450,427,040 bytes (17.18 GiB). Several sampled turns had empty visible output within the 256-token budget. It did not pass the target and is reference evidence only.
- Luna T1 source audit: the Rust loader accepts Gemma 4 Safetensors/EXL3, not `inkling2_loop` GGUF. The local MIT llama.cpp build contains Inkling2 model support, DSpark conversion, CPU expert split, and a server API with `/tokenize`, `/completion`, `/apply-template`, and `/metrics`; exact loading and speed remain unverified. First integration candidate is a Rust-supervised C++ server child. The parent must hold the existing GPU lock; the child must not try to take the same lock. Full audit: `research/t1-audit.md`.
- Upstream recheck (corrected by T1-C): the local checkout is `786da85942d22520a5384a7a8f447422a6b4994e`, and it does not contain upstream commit `55d4828` for Inkling Mini DFlash2. Official llama.cpp v1.1.0 has Inkling 2 family support but **not** the later merged PR #33073 for Inkling-2-Mini DFlash2. Use clean official commit `55d482814bb3b985daa7bfa175c6d628fc27beac` or a later pinned official master commit for candidate runs; use v1.1.0 only as pre-feature baseline. Do not modify the installed checkout. Full source comparison: `research/t1c-fork.md`.
- LocalLLaMA thread `https://www.reddit.com/r/LocalLLaMA/comments/1y5bqxj/3x_speedup_of_dflash2_for_inkling2m_on_llamacpp/` reports 51.0/51.2 code/prose tok/s for upstream 1.1.0 and 158.0/85.7 for a patched fork. These are external claims with a different or unspecified host/build, useful only as a lead. The thread links the fork fix `renoirvieir4/llama.cpp@0280b55a24727af3d2bb53dddb6faf1da358b44e`, which deserves a source audit and local A/B before any port.
- Luna T0 built a Ruby stdlib dry-run harness, but its first live-mode interface assumed a new coordinator adapter with `/generate` and `/prefill` routes. Those are not the existing llama.cpp API. Keep the dry-run/fixture checks as a reference, and revise the live client to use only verified llama.cpp routes before accepting or committing the harness. T0 did not load or start a model.
- This local oMLX run briefly overlapped a Qwen model service because the existing GPU job runner did not know about the separately launched process. The oMLX run was stopped, its model unloaded, and the Qwen service was stopped with the user's approval. All subsequent model work must verify that no other model process is present before starting.
- Splash already documents exact SSD expert streaming, ARC/LRU replacement, read-ahead, and memory planning in `~/.kaplumba/splash-runtime/server-src-9513de3/DEVELOPMENT.md:350-405` and `:188-249`. Cite exact source lines after rechecking the file before a port.
- Repository `crates/engine/src/model.rs` is a Rust/Metal engine; `crates/server/src/worker.rs` owns a non-Send engine on one thread; `crates/web-ui/` is the current browser client. The existing architecture has no Inkling/MoE route today. Confirm target design in T1 rather than assuming a model-family loader already exists.

## Integrity and environment

- Do not stage unrelated dirty files. Only stage this spec, and later the exact task files in their own commits.
- Model paths remain under `~/Downloads` and `~/.kaplumba/models/inkling-2-mini/`; never copy them into the repository.
- The live Qwen service was PID 73938 on port 19141 before the authorized stop. Restore the pre-task service configuration after the benchmark window, without changing its model files or settings.
- Do not claim acceptance coverage without sabotaging the tested branch and observing the test fail, then restoring the change. Keep those failure messages in this log.

## 2026-11-28 progress

- T0-B2 completed: direct server API harness covers nine sampled decode requests and twelve prefill requests. Offline syntax, fixtures, and 21-case dry-run passed (`490410d2`, hardened in `0986a912`). One live attempt exercised the API but its draft-mode flag was wrong; all partial speed results were discarded.
- Exact 8K follow-up prompt creation requires the server token count to equal 8,192; the harness stops if no exact template-rendered prompt can be constructed. The candidate client is not live-validated yet.
- Source audit T1-C rules out `v1.1.0` as the DFlash2 candidate; the official merged revision is `55d4828` (T1-C completion commit `9d5487f8`, status commit `57f21227`).
- Installed CMake 4.5.1 with Homebrew and built a clean official Metal server at `/tmp/inkling-llama-55/build/bin/llama-server`. The stale user checkout remains unchanged. Initial source build required 278 Ninja steps; official SHA confirmed as `55d482814bb3b985daa7bfa175c6d628fc27beac`.
- Clean build succeeded at official `55d482814bb3b985daa7bfa175c6d628fc27beac` using Metal (`cmake -S ... -B ... -G Ninja -DGGML_METAL=ON ...`, then `ninja -j 8 llama-server`). The first server command used `--spec-type draft-dflash2`, but the provided `dspark-Inkling-2-Mini-Q8_0.gguf` identifies as DSpark; the server explicitly rejected the mismatch (“use draft-dspark”) and ran target-only. Those partial numbers are invalid for the drafter candidate and were discarded. It showed target-only decode around 29 tok/s on short prompts and 26.7 tok/s on the 8K follow-up; prompt processing was ~243 tok/s at 8K. The process was stopped mid-prefill after detecting the mode mismatch; llama.cpp's Metal teardown asserted on SIGTERM during active work. Ensure the next script stops between requests and the server shuts down cleanly.
- The user-provided runtime mode is `--spec-type draft-dspark`, with `--spec-draft-sampling probabilistic` for target rejection sampling. The README documents probabilistic draft sampling as target rejection sampling. Next clean run switches to DSpark. `/usr/bin/time -l` was attached to the rejected target-only process, so its footprint is not accepted.
- Live trial found two benchmark harness requirements: a long HTTP read timeout for long prompts, and checking runtime `prompt_n` against the tokenized prompt count. Offline fixture coverage now checks mismatch behavior. Deliberate sabotage: changing expected prompt count to 3 made `--fixtures` fail with `completion prompt count mismatch: expected 3, got 2`; the restored file passed.
