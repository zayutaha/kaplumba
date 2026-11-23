# Spec 89 — plan
- DraftSelector.cpp: `static float draftTemperatureScale()` (env, cached), `params.temperature[lane] = T * scale`.
  Build in a separate dir `build-wt85b` (spec 88 bench uses build-wt85; never rebuild under a running bench).
- Identity: out/s88/ident_s88.py variant with SPLASH_DRAFT_TEMP_SCALE (greedy lanes; must be identical by code path).
- Screen: run69.py tg4, arms TS070/TS085/TS100/TS120, 3 rounds interleaved, collect tok/s and tok/cycle per turn.
- ABAB ×5 best vs 1.0.
Mapping: R1→code; R2→identity; R3→screen; R4→ABAB.
Risk: q too flat ⇒ more rejections; q too sharp ⇒ less mass on target's alternatives. The optimum is empirical.
