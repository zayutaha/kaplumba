# Qwen4 DFlash2 candidate

- Source: `RadixArk/Qwen4-35B-A3B-Dflash2`, revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.
- Converted outside the repository with the Qwen4 target tokenizer at revision `849378c8db0d4537b7c6731738147378729d8920`.
- The pinned safetensors SHA-256 was `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`; converted GGUF SHA-256 is `0b2accf6818853a81cb47faa4c12ff8bfa785dd007d22997ba635482e8741dd8` (764 MiB).
- Metadata reports DFlash architecture, five draft blocks, block size 8, selector top-k 16, Qwen4 tokenizer, and target layers `[20, 24, 28, 32, 36]` in the GGUF layer numbering.
- The upstream converter failed on the Qwen4 target tokenizer's newer class. `../dflash2-qwen4-converter.patch` records the temporary local-only workaround; the external llama.cpp checkout was restored clean afterward.
- Guarded 13,825-token repeated-archive run, 256 generated tokens, cache disabled, batch/ubatch 2048/1024: prefill 213.93 tok/s, generation 8.34 tok/s, sampled physical-footprint peak 1,315,368,704 B, draft acceptance 184/492 (37.4%). The 256 greedy output token IDs matched the no-draft control for this prompt. This candidate is slower than the no-draft median (250.27 pp/s, 15.01 tg/s), so it is rejected for the 12 GB profile.
- `llama.log`, `smoke.json`, and `probe.json` are the raw guarded loader and decode records. The short smoke accepted all 13 proposed tokens; that is only a loader sanity check, not a quality result.
