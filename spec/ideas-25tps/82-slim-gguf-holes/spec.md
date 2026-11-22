# Spec 82 — free unused model bytes on disk (user request 2026-11-22)

## Goal
Remove model files nothing reads, without changing outputs, speed or memory.

## Finding (MEASURED)
- `~/.kaplumba/models/splash-iq3-packed/experts.idx` keys are tensor offsets RELATIVE to the GGUF data section
  (first key 902686720 = first expert rel offset); the engine looks up ABSOLUTE offsets
  (`GgufPreparation.cpp:607` dataOffset()+offset; data start 11024384). 0 of 73728 lookups can hit
  (bench/holes82.py analysis); every server log prints `packed experts: lookup missed, reading the GGUF`.
- experts.bin also holds the bytes at the relative positions (11 MB before each expert), i.e. wrong data.
- So the engine has read every expert from the GGUF; the packed file was dead weight. Only other dependency,
  `lookaheadPartialMode()` default (`ExpertLookahead.hpp:57`), is overridden by SPLASH_LOOKAHEAD_PARTIAL=1 in splash-chat.

## Done
- Deleted splash-iq3-packed (47.6 GiB). Engine falls back with one log line (`.idx or .bin is missing`), same reads.
- Not done: punching the GGUF expert ranges (holes82.py punch) — UNSAFE now, the engine reads them.

## Open
- Possible speed win: rebuild the packed file with absolute keys (earlier spec splash-stack-wins measured packed ≈ +1 tok/s);
  then the GGUF expert ranges could be hole-punched (~50 GB). Needs a live identity + speed run; user decides.
