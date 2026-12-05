# Studio image downscale (quality-gated)

## Goal
Cut image TTFT (today ~10.5 s prefill + 17 s warm-up for a 4032×3024 phone photo, 4073 image tokens —
spec/studio-ttft-variance R7) by resizing photos in the browser before upload, but only to the smallest size
whose answers are indistinguishable from full size. Also cuts the 3 MB re-upload per turn on Wi-Fi.

## Agreed (user, 2026-12-05)
"As long as it doesn't affect quality we can downscale a bit." Quality is the gate; speed is the reward.

## Non-goals / restrictions
- No quality loss: a size is allowed only if the quality check (below) shows no answer degradation.
- Never upscale; images already at or below the chosen size are sent byte-for-byte unchanged.
- No change to Splash, the projector, MAX_PIXELS or the engine. PDFs untouched.
- Keep the attachment preview, drag-and-drop, warm-up reuse (spec/studio-attachment-latency) working.

## Requirements
- R1 Quality check: ≥12 images that stress detail (rendered exam-paper pages with small print and formulas,
  diagrams with labels, a real photo), each with a question whose answer needs fine detail. Run at full size,
  2048 and 1536 long side, same seed/greedy, effort minimal; score exact-answer agreement with full size.
- R2 Pick the smallest size with agreement equal to full size (ties to the larger). If none, ship nothing.
- R3 Resize in studio.html addFiles via canvas (long side ≤ chosen size, JPEG q 0.92 for photos, PNG kept PNG),
  before the data URL is made; preserve EXIF orientation.
- R4 Measure TTFT/warm-up before vs after for the same photo.

## Acceptance criteria
- Quality table recorded; chosen size has full-size agreement. TTFT/warm-up gain measured. Browser check: attach,
  preview, send, follow-up all work.

## Open questions
- none
