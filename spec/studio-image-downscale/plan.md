# Plan
- Test images: render pages of `class-12-physics-ray-optics-and-optical-instruments-pyq.pdf` to 4032-px-long PNG/JPEG
  (sips/pdftoppm if present), crop regions with small print, plus a real photo; resize variants with `sips -Z`.
- Quality harness `spec/studio-image-downscale/quality.mjs`: POST /v1/chat/completions to the side gateway with
  temperature 0, one image + question, compare answers (normalized) to the full-size answer and to the known key.
- Then implement R3 in studio.html (after spec/studio-prompt-rewrite's suite run finishes, same file).
- Risk: greedy answers can differ by wording; score on extracted key facts, not raw text.
## Requirement → task
R1 T1,T2 · R2 T3 · R3 T4 · R4 T5
