# Spec 90 — plan
- runtime/metal/abi/Sampling.h: `float position_scale[8]` at the end of SelectorBatchParams; static_assert +32 bytes.
- sampling.metal ~1430: divide by `params.temperature[batch] * params.position_scale[position]`.
- DraftSelector.cpp: parse env once (7 values), fill position_scale (1.0 default, [7] = 1.0).
- Build in build-wt85c (metallib changes → shader cache recompile once; warm with out/s88/warm_cache.py pattern).
- Bench: run69 arms on top of S88 flags.
Mapping R1→code, R2→ident, R3→screen, R4→ABAB. Risk: metallib rebuild cost (~13 min compile once).
