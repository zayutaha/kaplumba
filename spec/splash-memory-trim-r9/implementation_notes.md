# Implementation notes — splash-memory-trim-r9

- 2026-11-08 audit (orchestrator): expert data does not compress losslessly (zstd-19 3.2%). BF16 hc_* projections are already converted to Q8_0 at load (GgufImage.cpp:434-447), so a 12-bit exact BF16 format only applies to ~0.25 GB of remaining BF16 (router etc., about −60 MB) and is deferred to T6. Details in ~/.kaplumba/scratch/research/agy/tried-ledger.md "Memory audit r9".
