# 43 dflash-8bit-multiturn — run the DFlash drafter at 8-bit and measure multi-turn sampled tg/s
User request 2026-11-15: "Try running dflash at 8 bit (with multi turn sessions) and see if that helps."
## Facts
- DFlash drafter is loaded as BF16 (DraftCheckpoint.cpp:14-49, ~523 MB incl. 254 MB selector codebooks). Codebook int8 alone:
  agent/memsplit dbfa39a (SPLASH_DRAFT_CODEBOOK_INT8=1): −79 MB footprint, exact, tg/s −1.5% (noise), tau roughly unchanged.
- The engine already quantizes BF16 → Q8_0 at load for hyper-connection weights (GgufImage.cpp:43, 121-123 quantizedOrQ8_0,
  reference quantize_row_q8_0_ref) — reuse it for drafter weights.
- Output exactness: the drafter only proposes; verify is exact (sampled: distribution-exact, uses the drafter's q). So 8-bit
  draft cannot change the output distribution, only acceptance (tau) and draft GPU time.
- Production launcher: ~/.kaplumba/bin/splash-chat (SPLASH_KEEP_LANE=1, IDLE_REPLAY=1, DRAFT_MATCH_SAMPLER=1, lrfu, slots table).
## Goal
Measure whether an all-8-bit drafter (Q8_0 for every drafter weight matrix; plus int8 codebooks) improves sampled tg/s in
MULTI-TURN sessions, and its memory effect.
## Requirements
R1 Implement SPLASH_DRAFT_Q8=1 (default off): drafter BF16 matrices → Q8_0 at load, using the existing quantizer and Q8_0
   kernels; codebooks int8 (cherry-pick dbfa39a). Report bytes saved (Metal allocation + phys_footprint bytes).
R2 Drafter GPU ms per cycle before/after (per-op timer or CYC stamps), and offline/online tau.
R3 Exactness: greedy identity 2 prompts x 256 tok (verify must be unchanged) + sabotage check; and a coverage check that the
   tau measurement detects a broken drafter (sabotage → tau ≈ 1).
R4 Multi-turn benchmark: a fixed 4-turn chat script (e.g. 4 user turns, each reply 256-512 sampled tokens, recommended
   sampling, seed fixed), same server process across turns (KEEP_LANE), fresh server per arm rep. Report per-turn and overall
   tg/s, TTFT per turn, tau, MB/token, kept-hit. ABAB >=3 pairs base vs Q8 (and codebook-int8-only as a third arm if time).
## Acceptance
Keep if overall multi-turn tg/s median >= +3% with non-overlapping ranges, footprint not up (it should drop). If tg/s is flat
but memory drops with tau unchanged, report clearly and recommend (memory win counts per user rule) — do not deploy without
the coordinator. Kill otherwise, with numbers.
## Restrictions
One model process at a time; own worktree ~/.kaplumba/dev/wt-dflash8 (branch agent/dflash8 from agent/stack); unique port (not
18971/18983); never wrap harness in lockf; foreground bench runs.
