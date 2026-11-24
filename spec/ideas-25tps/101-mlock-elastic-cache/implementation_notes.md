# implementation notes
- Part A worker done; agent/101-lock ffc3a09. LIVE (MEASURED, build-101, quick tg4, 2 reps interleaved):
  "[mlock] locked 9.18 GiB of 9.18 GiB (89 regions), failures 0, untouched-at-lock 0.00 GiB" (+0.01 GiB Private).
  no hog: OFF 12.91/13.06, LOCK 12.61/12.77 (−2%, inside the run spread); footprint steady 10.41 both.
  6 GB hog (python bytearray touched, held during runs): OFF 12.44/12.78, LOCK 12.89/12.33 — no difference: under
  this load macOS drops file cache first (filecache 5.9 → 5.4 GB) and never touched model pages. The lock is
  insurance for heavier pressure (the historic 1.4 tok/s collapse), not a speed lever. Identity running.
