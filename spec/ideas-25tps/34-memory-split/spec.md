# 34 memory-split — free ~600 MB, give ~half back to the expert cache
User decision 2026-11-15: split. Net phys footprint must DROP by >= ~250 MB vs baseline, and tg/s should rise.
Source: agy r42 turn2 #2 (~/.kaplumba/scratch/research/agy/r42/turn2-full.md); tried-ledger.md:87-92.
## Candidates (verify each; numbers are from ledger, re-measure)
C1 SPLASH_STREAM_TOKEN_EMBD=1 (exists, d31ea60, −322 MiB), off in ~/.kaplumba/bin/splash-chat. Check its tg/s cost.
C2 Draft selector codebooks BF16→int8 (DraftCheckpoint.cpp:90-91, 254 MB → ~127 MB). Output stays exact (draft only
   proposes); acceptance may drop — gate with an acceptance measurement (tau) before keeping.
C3 Any other static over-allocation found in the 14.88e9 resident breakdown (ledger:87). Only if measured.
## Restrictions
Exact output (greedy identity 2 prompts x 256 tok + sabotage check). No KV quantization changes. Footprint measured
precisely: phys_footprint peak in bytes (`/usr/bin/time -l` "peak memory footprint" or `footprint -p <pid>` in bytes) —
the abab.py rounded-GB reading is NOT acceptable.
## Requirements
R1 Baseline footprint (bytes) + tg/s, prod config.
R2 Apply C1 (and C2 if its tau loss <1%); measure freed bytes.
R3 Raise --expert-memory by ~half the freed bytes (launcher 9200M → 9200M + freed/2).
R4 ABAB >=3 pairs, 1024 sampled tok, seed 42: base vs split. Report tg/s medians+ranges, tau, demand MB/cycle, footprint.
## Acceptance
Keep if footprint drops >= 250 MB AND tg/s median >= base (non-negative, ranges reported). If tg/s gain is within noise
but memory drops, still keep (memory reduction is a win per user rule) — report clearly. Deploy by editing
~/.kaplumba/bin/splash-chat (backup first) only on keep.
