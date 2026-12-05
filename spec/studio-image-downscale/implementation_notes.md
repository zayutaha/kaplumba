# Implementation notes

## T1–T4 (2026-12-05)
- Items: 8 pages of class-12-physics-ray-optics-and-optical-instruments-pyq.pdf rendered by pypdfium2 at 4032 px long side, saved as JPEG (PIL default q75) at full/2048/1536; 2 items per page (copy options of question N; copy the [year set] tag). Images in the session scratchpad (imgq/), not committed.
- First run (results/t2-quality-outage.*) is invalid: Studio restart at 10:05:58 → every reply was an error body, scored 0. quality.mjs now throws on non-OK/empty replies.
- Valid run (results/t2-quality.*): full / 2048 / 1536 all mean 1.000, 0 items worse than full. Prompt tokens 4098 / 1972 / 1140; mean latency 8.5 / 7.1 / 4.9 s. → R2 pick: 1536 (smallest tested size with no loss). Smaller sizes were not tested, so 1536 is the floor we can claim.
- T4: `shrinkImage()` before files.push in addFiles: createImageBitmap(imageOrientation:"from-image") → canvas (high smoothing) → PNG stays PNG, JPEG/WebP → JPEG q0.92; GIF and ≤1536 px images untouched; any error → original. Browser check (browser.cjs): 4032 px JPEG → 1086×1536 (711 KB → 214 KB), 1000 px JPEG untouched, 3000 px PNG → PNG 1085×1536. EXIF rotation path not exercised (test images have no EXIF).
