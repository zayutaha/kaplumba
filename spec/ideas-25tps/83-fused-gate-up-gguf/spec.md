# Spec 83 — fuse gate+up experts inside the normal GGUF (user request 2026-11-22)

## Goal
Make each routed expert's weights sit closer together on disk (3 reads -> 2), keeping a standard GGUF
(llama.cpp's `ffn_gate_up_exps` layout, already supported by the engine: `GgufImage.cpp:154-172`),
and keep it only if live decode is faster with identical outputs.

## Restrictions
- Format stays GGUF v3; only tensors renamed/merged: per layer `ffn_gate_exps` + `ffn_up_exps` ->
  `ffn_gate_up_exps` [2560, 1280, 512], expert e = gate rows then up rows. Every other tensor byte-identical.
- Only the target shard 1 changes (`splash-iq3-abliterated/IQ3_S/...-00001-of-00002.gguf`); shard 2, drafter untouched.
- Original kept until the live gate passes; then the new file replaces it (user: "in place").
- No output change: greedy token-identical and seeded-sampled text-identical vs original.
- No memory growth (10.7 GB config, EXPM 4950M). One model process at a time via gpujob.

## Requirements
- R1 build tool writes the fused shard (split.tensors.count 1224 -> 1176) and verifies every byte
  against the original offline (sabotage: flip one byte -> verify must fail).
- R2 live A/B: original vs fused, ABAB, greedy identity + sampled tg4 speed (run69 harness), swap via the
  `.resolved/.../target/` symlink. Gate: identical outputs AND median tok/s higher than spread.
- R3 if gate passes: replace original with fused (rename), remove the old; else delete the fused file.

## Open questions
- Engine reads consecutive experts in one request via `storedRepackRows` only within one source tensor; fused
  makes one source per expert, so multi-expert runs may fall back to `readRepackRows` (possible slowdown). R2 decides.
