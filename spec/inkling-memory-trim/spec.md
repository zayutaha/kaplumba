# inkling-memory-trim

## Goal
Lower the Splash engine's resident memory (excluding the KV cache) for Inkling 2 Mini, with no change in output (exact same weights, bf16 KV) and no change in decode / prefill / TTFT speed. Today (2026-11-29): 13.2 GB at ready; 5.0 GB of that is not model weights (see implementation_notes.md).

## Non-goals / restrictions
- No quality loss, no weight or KV quantization, no smaller expert cache (measured speed loss: spec/inkling-expert-offload-sweep).
- No new hardware, no llama.cpp. One model process at a time (engine lock).
- Studio PDF/image first-token behaviour must not regress (attach already pre-encodes; follow-ups 0.4-0.6 s).
- Engine source: ~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src (builds with `make BUILD=<dir>`). Never replace the running binary without a backup and a matched A/B.

## Requirements
R1. The vision tower weights (0.64 GB BF16) are not resident while no image needs encoding. They are written back (from the mmproj) when a request needs an encode, and given back once the encoder is idle.
R2. Investigate the 1.15 GB shared prefill scratch, and the other fixed items (draft 0.43, reserves 0.8, embedding table 0.93, output head 0.32): for each say whether it can be shrunk or made lazy with no speed loss, with a measurement.
R3. Every change is A/B measured (interleaved, medians): decode tok/s, cold prefill tok/s, TTFT of a cached follow-up, and the first image/PDF attach time. Memory is read from `footprint` and `/status`, not guessed.
R4. Greedy output of a fixed prompt set (text and image) is byte-identical before/after.

## Acceptance
- ready footprint lower by at least the vision weights (about 0.6 GB) with an image-free session; an image request still works and encodes identically; speed deltas within noise.
- Each investigated item in R2 has a written verdict.

## Open questions
- Whether restoring 0.64 GB from the mmproj on first image costs more than ~1-2 s (measure).
