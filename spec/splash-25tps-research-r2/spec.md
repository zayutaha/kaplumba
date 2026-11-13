# splash-25tps-research-r2 — find a completely different route to 25 tg/s

## Goal
Current chat decode: ~17.7 tg/s sampled (stack: packed experts + 1-layer partial lookahead, DFlash drafter tau ~2.68).
Find 3 candidate approaches, NOT in the dead list, that could plausibly reach 25 tg/s sampled; rank them with
back-of-envelope numbers from this box's measurements; recommend one for implementation.

## Restrictions
- No model runs, no code edits outside this folder. Research only (repo specs/notes, code reading, web).
- Exact output only (verify-gated); no KV quantization; no memory increase; single-user.
- Dead (do not propose): deeper lookahead (depth>1), reader count, zstd/lossless expert compression,
  KQuant/MLX 4-bit, drafter fine-tune (ft3 +0.8%, ft4 -0.1%), memory-neutral cache swap (~+0.5),
  "submit reads earlier" variants, bigger expert cache (memory).

## Facts to use
step ~123 ms = GPU+CPU 57 ms + SSD wait 66 ms; demand 109 MB/token, speculative 149 MB/token;
disk ceiling ~4.4 GB/s; perfect-foresight ceiling ~20 tg/s with current drafter; tau ~2.68; pos acc 90/61/35%.
See spec/splash-ssd-stall-rootcause/report.md, spec/splash-drafter-whatswrong/, spec/splash-new-approach-r1/.

## Requirements
R1 report.md: 3 approaches, each: idea (plain), why it beats the ceiling, estimated tg/s with arithmetic, memory effect, exactness argument, effort, biggest risk.
R2 each approach checked against the dead list and existing specs (cite path) so it is not a repeat.
R3 one recommendation + what a first cheap measurement would be.

## Acceptance
report.md exists, committed, under 150 lines.
