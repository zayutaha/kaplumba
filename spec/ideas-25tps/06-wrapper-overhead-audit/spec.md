# 06 wrapper-overhead-audit — find the 19% lost between the engine and the chat window
## Goal
Step model says ~21.8 tg/s raw; chat measures 17.7 (factor 0.81). ~10 ms/token disappears outside the model:
the Python server, SSE streaming, detokenization, or how tg/s is counted. Recover it: 17.7 → up to ~21.
## Restrictions
No change to model output; no memory increase; measurement ABAB; do not touch engine kernels.
## Requirements
R1 Three-way timing (engine direct / server / splash-chat) on one 300-token reply, ABAB x3.
R2 Component attribution of the gap with numbers. R3 Fix the largest cheap item behind a flag; re-measure.
## Acceptance
Gap explained to within 2 ms/token; ≥+1.5 tg/s in splash-chat, or a written proof the gap is a counting artifact.
