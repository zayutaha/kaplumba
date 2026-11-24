# plan
agy reads ExpertStore.cpp read paths (readPiece, readers, census/trace flags), adds minimal flag-gated classification if needed, runs 1-3 quick gpujob runs, writes report.

## Parallel track (user 2026-11-24 "use codex if you need to"): Codex idea hunt, read-only
Codex reads the decode path of agent/93-pen (ExpertStore.cpp read/readers/round planning, Qwen4ExpTarget decode
loop, moe kernels dispatch) and answers in out98/codex-ideas.md: the 3 changes with the largest DERIVED tok/s gain
that are exact, add no memory, need no new hardware/retraining — given MEASURED facts: ~190 ms cycle, SSD ~77% busy
(~46 ms idle/cycle), arena hit ~52%, page cache holds most experts and serves many arena misses (uncached reads −31%),
read-ahead 4→12 was +7%, lookahead depth 2/3 −10%, pipeline rounds 0 with prefetch on, repack 0.13 ms/block.
Focus: ordering page-cache-resident reads ahead of SSD reads, overlapping copy/repack with GPU, idle SSD time,
critical-path waits. Each idea: mechanism, file:line, why exact, arithmetic, cheapest test (existing flag or small
code). No edits, no builds, no model runs.
