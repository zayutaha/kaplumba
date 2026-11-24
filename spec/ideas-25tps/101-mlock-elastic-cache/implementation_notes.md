# implementation notes
- Part A worker done; agent/101-lock ffc3a09. LIVE (MEASURED, build-101, quick tg4, 2 reps interleaved):
  "[mlock] locked 9.18 GiB of 9.18 GiB (89 regions), failures 0, untouched-at-lock 0.00 GiB" (+0.01 GiB Private).
  no hog: OFF 12.91/13.06, LOCK 12.61/12.77 (−2%, inside the run spread); footprint steady 10.41 both.
  6 GB hog (python bytearray touched, held during runs): OFF 12.44/12.78, LOCK 12.89/12.33 — no difference: under
  this load macOS drops file cache first (filecache 5.9 → 5.4 GB) and never touched model pages. The lock is
  insurance for heavier pressure (the historic 1.4 tok/s collapse), not a speed lever. Identity running.
- Identity (greedy, s93 vs build-101 + SPLASH_MLOCK=1): 4/4 MD5 bit-identical, sabotage caught.
- DEPLOYED: splash-chat BIN → bin/stack-s101/splash, ENGINE_ENV += SPLASH_MLOCK=1 (backup splash-chat.bak-20261124d).
  Smoke through splash-chat: 11.97 / 10.40 tok/s (lower than s93 smoke 12.51/12.79, but a Part-B worker build was
  compiling concurrently); "[mlock] locked 9.18 GiB of 9.18 GiB". Re-check speed on an idle box.
- Part B worker done; agent/101-elastic c532b36 (+ growth delay commit). LIVE (MEASURED, quick tg4, 2 reps):
  margin 1 GiB: tier never grew (grow-refused every lookup: macOS keeps free_count ≈ 0, spare RAM is file cache);
  LOCK 13.50/13.64 vs ELAST 13.09/13.37 (noise). Lock-only speed on an idle box confirmed (13.5–13.6).
  margin 0: startup memory audit failed (tier allocated during warmup counted in device.currentAllocatedSize) ⇒ fixed
  with SPLASH_EXPERT_ELASTIC_AFTER (no growth before 2000 lookups). Then: LOCK 13.41/13.64 vs EL0 9.86/10.51 (−24%),
  footprint steady 13.9–14.5 GB vs 10.41 (purgeable chunks DO count in phys_footprint while non-empty), file cache
  5.7 → 2.9–3.2 GB (the tier displaced the page cache's experts).
- VERDICT Part B: KILLED (slower, and violates "footprint must not grow"). The OS page cache already is the elastic
  cache the user asked for. Part A (SPLASH_MLOCK) stays deployed.
