# Tasks

- [x] T1. Download and verify both pinned shards outside the repository. Aria2 reported successful SHA-256 verification on both files.
- [x] T2. Provide a guarded llama.cpp launcher. Verify executable flags and guard behavior without loading the model.
- [x] T2b. Add a streamed response probe for TTFT, server timings and greedy token IDs.

- [ ] T3. Establish repeated same-machine baseline and exact-output checks; include peak physical footprint, TTFT, prefill and decode measurements.
- [x] T4. Compare reference expert streaming and cache strategies (Splash Strata and llama.cpp forks); document which mechanisms fit Qwen4 and this Mac. Direct-read fork predates the pinned tensor schema; CUDA cache fork has no Metal backend; only compatible mechanisms remain candidates. Commit: `bea40be1`.
- [x] T5a. Screen 0/2/8 GiB expert caches on the same 13K prompt; compare 256 greedy output IDs, decode/prefill, physical footprint and swap. Exact IDs matched; no-cache won both speed metrics and 8 GiB regressed. Commit: `9f997b7c`.
- [x] T5b. Fetch and convert the compatible Qwen4 DFlash2 draft outside the repository; verify the guarded llama.cpp draft loader and decode. Evidence: `evidence/dflash2/`; Commit: `d4d4a540`.
- [x] T5c. A/B no-draft, built-in MTP and DFlash2 under the 12 GB process-footprint cap. MTP2 matched all IDs on two prompts but trades prefill/TTFT for decode speed; MTP3/4 changed output early; DFlash2 lost. No combined profile retained. Evidence: `evidence/t5-speculative/`; commit: `03c0920b`.
- [x] T5d. Compare GPU residency for the last eight expert layers with the fastest cache profile; retain only exact-output speed wins. IDs matched but there was no measurable speed win; keep all experts CPU-resident. Commit: `196ae488`.
- [x] T5e. Screen cache-miss CPU share and `--load-mode none` / `dio` independently against the mmap/no-cache control. CPU share changed the first output token and reduced both speeds; `none` and `dio` exceeded 12 GB during load. No candidate retained. Evidence: `evidence/t5-cache-tuning/`; commit: `fea81d38`.
- [x] T5f. Compare `ngram-mod` drafting with the no-draft control on the repeated-archive and semantic prompts. IDs matched on both; decode improved about 5% only on the repeated prompt and fell about 2% on the semantic prompt. No general default retained. Evidence: `evidence/t5-ngram-mod/`; commit: `b6fae80c`.
- [x] T6a. Screen batch 4096/ubatch 2048 against 2048/1024 on the same 13K prompt. Output IDs matched; the observed differences were within run variation, so keep 2048/1024. Evidence: `evidence/t6-tuning/batch-size/`; commit: `181a8a15`.
- [x] T6b. Screen `ngram-simple` against the no-draft control. It matched IDs but reduced generation speed from about 15 to 7 tok/s; reject. Evidence: `evidence/t6-tuning/ngram-simple/`; commit: `181a8a15`.
- [x] T6c. Screen `ngram-map-k` against the no-draft control. It matched IDs but reduced generation speed to 7.94 tok/s; reject. Evidence: `evidence/t6-tuning/ngram-map-k/`; commit: `3ba4cb16`.
- [x] T6d. Screen batch 8192/ubatch 4096 and batch 16384/ubatch 8192. The 8192 setting slightly raised prompt speed but lowered generation speed; 16384 lowered both. Exact IDs matched; keep the 2048 balanced profile. Evidence: `evidence/t6-tuning/batch-size-{8192,16384}/`; commit: `b971eb80`.
- [x] T6e. Screen 14 prompt threads with 10 generation threads. Two runs were within the ordinary run spread (250–251 pp/s, 15.3–15.8 tg/s), exact IDs matched; keep the default thread split. Evidence: `evidence/t6-tuning/threads-batch-14/`; commit: `15fcb652`.
- [x] T6f. Screen a 512 MiB GPU expert cache against cache-disabled. It matched output but fell to 242 pp/s / 8.37 tg/s; keep cache disabled. Evidence: `evidence/t6-tuning/cache512/`; commit: `8fcbf463`.
- [x] T6g. Screen the current Strata Qwen4 Metal engine against the pinned GGUF while preserving full-precision KV and the 12 GB cap. It forces int8 KV on Metal and expects an expert pack not present in the raw GGUF setup, so it cannot be used without violating the quality constraint; no model load or speed result was accepted. Splash source compilation is separately blocked because this Mac has no Metal shader compiler. Evidence: `evidence/t6-tuning/strata-q4-lite/`; commit: `6dafbed5`.
- [ ] T6h. Screen the one- and two-layer GPU-resident MoE edge of `--n-cpu-moe` with cache off against all-CPU experts; use the same greedy semantic prompt, exact token IDs and 12 GB footprint guard.
- [ ] T6. Measure the best profile against the 90 generated tokens/s and 800 prompt tokens/s targets; keep iterating and document bottlenecks until reached or a hard limit is demonstrated.
- [ ] T7. Save the verified fastest profile and confirm whether oMLX can meet the same cap independently.
